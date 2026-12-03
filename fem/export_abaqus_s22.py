"""Extract the last converged CPS3 stress field from the Abaqus ODB.

Run in the fem directory:
abaqus python export_abaqus_s22.py slag_elastic_checked.odb results
"""
from __future__ import print_function

import io
import json
import os
import sys

from abaqusConstants import INTEGRATION_POINT
from odbAccess import openOdb


def values_as_tuple(field_value):
    try:
        return field_value.data
    except (RuntimeError, TypeError):
        return field_value.dataDouble


def export(odb_path, output):
    odb = openOdb(odb_path, readOnly=True)
    try:
        root = odb.rootAssembly
        instance, = [item for item in root.instances.values() if len(item.elements)]
        step = odb.steps['ElasticCompression']
        frame = step.frames[-1]
        if abs(frame.frameValue - 1.0) > 1e-8:
            raise ValueError("The final frame is not the completed compression step.")
        stress = frame.fieldOutputs['S'].getSubset(
            region=instance, position=INTEGRATION_POINT)
        s22_index = stress.componentLabels.index('S22')
        by_element = {}
        for value in stress.values:
            if value.elementLabel in by_element:
                raise ValueError("Expected one integration point per element.")
            by_element[value.elementLabel] = float(values_as_tuple(value)[s22_index])
        if len(by_element) != len(instance.elements):
            raise ValueError("Element stress output count does not match the mesh.")
        node_coords = {int(node.label): node.coordinates for node in instance.nodes}
        min_y = min(float(coord[1]) for coord in node_coords.values())
        max_y = max(float(coord[1]) for coord in node_coords.values())
        top = {label for label, xyz in node_coords.items() if xyz[1] == max_y}
        bottom = {label for label, xyz in node_coords.items() if xyz[1] == min_y}
        rf2 = {}
        u2 = {}
        for field_name, destination in [('RF', rf2), ('U', u2)]:
            for v in frame.fieldOutputs[field_name].getSubset(region=instance).values:
                destination[v.nodeLabel] = float(values_as_tuple(v)[1])
        reaction_top = sum(rf2[label] for label in top)
        reaction_bottom = sum(rf2[label] for label in bottom)
        if abs(reaction_top + reaction_bottom) > 1e-5 * abs(reaction_top):
            raise ValueError("Top and bottom vertical reactions do not balance.")
        with io.open(os.path.join(output, 'abaqus_nodes.csv'), 'w', encoding='ascii') as out:
            out.write(u'node_id,x_mm,y_mm\n')
            for label, xyz in sorted(node_coords.items()):
                out.write(u'%d,%.10g,%.10g\n' % (label, xyz[0], xyz[1]))
        with io.open(os.path.join(output, 'abaqus_s22.csv'), 'w', encoding='ascii') as out:
            out.write(u'element_id,node_1,node_2,node_3,s22_mpa\n')
            for elem in sorted(instance.elements, key=lambda e: e.label):
                if elem.type != 'CPS3':
                    raise ValueError("Unexpected element type %s." % elem.type)
                a, b, c = elem.connectivity
                out.write(u'%d,%d,%d,%d,%.9g\n' %
                          (elem.label, a, b, c, by_element[elem.label]))
        metadata = {
            'job': os.path.basename(odb_path), 'step': step.name,
            'increment': frame.incrementNumber, 'frame_value': frame.frameValue,
            'node_count': len(node_coords), 'element_count': len(by_element),
            'element_type': 'CPS3', 'field_position': 'INTEGRATION_POINT',
            'component': 'S22', 's22_positive': 'tension',
            'top_u2_mm': sum(u2[label] for label in top) / len(top),
            'bottom_u2_mm': sum(u2[label] for label in bottom) / len(bottom),
            'top_rf2_N': reaction_top, 'bottom_rf2_N': reaction_bottom,
        }
        with io.open(os.path.join(output, 'abaqus_s22_metadata.json'), 'w', encoding='ascii') as out:
            out.write(u'%s\n' % json.dumps(metadata, indent=2, sort_keys=True))
        print('Extracted %d Abaqus integration-point stresses.' % len(by_element))
        print('S22 range: %.7g to %.7g MPa.' % (min(by_element.values()), max(by_element.values())))
        print('Nodal vertical reactions: %.7g and %.7g N.' % (reaction_top, reaction_bottom))
    finally:
        odb.close()


if __name__ == '__main__':
    export(sys.argv[1], sys.argv[2])
