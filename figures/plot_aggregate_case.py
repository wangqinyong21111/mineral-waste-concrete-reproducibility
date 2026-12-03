from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from plot_core import ROOT, DARK, TEAL, GOLD, RED, GRAY, LIGHT, panel, export, plt, np, pd

DATA = ROOT/"data"
RESULTS = ROOT/"analysis"/"results"
SOURCE = "10.3390/buildings14082548"


def comparisons():
    blends = pd.read_csv(DATA/"processed"/"aggregate_mix_proportions.csv")
    props = pd.read_csv(DATA/"processed"/"aggregate_material_properties.csv").set_index("original_material_label")
    measured = pd.read_csv(DATA/"aggregate_evidence.csv")
    source = blends[blends.doi == SOURCE].set_index("mix_id")
    copper = measured[(measured.doi == SOURCE) & (measured.age == 28)].set_index("mix_id")
    table = []
    for name, density_key, ids, doses, strength in [
        ("Copper slag", "CS", ("Z-1","W1+1","W1+2","W1+3"), None, None),
        ("Steel slag", "SS fine", ("Z-1","W3+1","W3+2","W3+3"),
         [0,174,261,348], [24.1,27.2,26.2,27.7]),
    ]:
        sand = source.loc[["Z-1","W1+1","W1+2","W1+3"],"natural_fine_kg_m3"].to_numpy()
        dosages = (source.loc[list(ids),"copper_slag_fine_kg_m3"].to_numpy()
                   if doses is None else np.asarray(doses))
        strengths = copper.loc[list(ids),"strength"].to_numpy() if strength is None else np.asarray(strength)
        volume = np.asarray([0.,.2,.3,.4])
        rho, rho_sand = props.loc[[density_key,"River sand"],"particle_density_kg_m3"].to_numpy()
        expected = volume*rho/(volume*rho+(1-volume)*rho_sand)
        calc_mass = dosages/(dosages+sand)
        if not np.allclose(expected, calc_mass, atol=.0013):
            raise ValueError("Reported masses do not match the equal-volume design")
        for i, (idx,v,d,m,formula,y) in enumerate(zip(ids,volume,dosages,calc_mass,expected,strengths)):
            table.append(dict(doi=SOURCE, material=name, mix_id=idx,
                         volume_replacement=v, reported_mass_fraction=m,
                         density_based_mass_fraction=formula, natural_sand_kg_m3=sand[i],
                         waste_aggregate_kg_m3=d, particle_density_kg_m3=rho,
                         cylinder_or_cube="100 mm cube", strength_28d_mpa=y,
                         n=3, feasible_at_28_mpa=y>=28,
                         mass_source="Table 3 or 4",
                         strength_source="Section 3.3 and Fig. 12(a)"))
    frame=pd.DataFrame(table)
    within=frame[frame.feasible_at_28_mpa].copy()
    frame["pareto_28_mpa"] = False
    for index,row in within.iterrows():
        x,y = row.waste_aggregate_kg_m3,row.strength_28d_mpa
        other_x,other_y = within.waste_aggregate_kg_m3,within.strength_28d_mpa
        frame.loc[index,"pareto_28_mpa"] = not ((other_x>=x)&(other_y>=y)&((other_x>x)|(other_y>y))).any()
    return frame,props


def plot():
    table,props=comparisons()
    dst=RESULTS/"aggregate_density_case.csv"
    table.to_csv(dst,index=False,float_format="%.8g")
    prop_path=DATA/"processed"/"aggregate_material_properties.csv"
    fig, ax=plt.subplots(2,2,figsize=(7.0,5.45),constrained_layout=True)
    a,b,c,d=ax.ravel()
    styles={"Copper slag":(RED,"o"),"Steel slag":(DARK,"s")}
    panel(a,"a","Measured particle density")
    keys=["River sand","CS","SS fine","IS"]
    names=["River sand","Copper slag","Steel slag","Iron sand"]
    density=props.loc[keys,"particle_density_kg_m3"].to_numpy()
    a.barh(np.arange(4),density,color=[GRAY,RED,DARK,TEAL],height=.55)
    for i,dn in enumerate(density):
        a.text(dn+62,i,f"{dn:,.0f}",ha="left",va="center",fontsize=8)
    a.set(yticks=range(4),yticklabels=names,xlim=(0,5100),
          xlabel="Particle density (kg/m³)",xticks=[0,1000,2000,3000,4000,5000])
    a.ticklabel_format(axis="x",style="plain")
    a.invert_yaxis()
    a.grid(axis="x",lw=.55,color=LIGHT)
    panel(b,"b","Equal-volume dose conversion")
    x = np.linspace(0,.5,101)
    rho_sand=props.loc["River sand","particle_density_kg_m3"]
    b.plot(x,x,ls="--",color=GRAY,lw=.8,label="Equal mass and volume fractions")
    for name,(color,marker) in styles.items():
        z=table[table.material==name]
        rho=z.particle_density_kg_m3.iloc[0]
        b.plot(x,x*rho/(x*rho+(1-x)*rho_sand),color=color,lw=1.2)
        b.scatter(z.volume_replacement,z.reported_mass_fraction,color=color,marker=marker,
                  label=name,s=18,zorder=3)
    b.set(xlim=(-.012,.52),ylim=(-.015,.59),xlabel="Fine aggregate replaced by volume",
          ylabel="Slag share of fine aggregate mass")
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper left",handletextpad=.36,borderaxespad=.55,labelspacing=.24)
    panel(c,"c","28-day strength by replacement")
    c.axhspan(28,32,color="#E6F6EF",zorder=0)
    c.axhline(28,linestyle="--",lw=.8,color=TEAL)
    for name,(color,marker) in styles.items():
        z=table[table.material==name]
        c.plot(100*z.volume_replacement,z.strength_28d_mpa,color=color,lw=1.5,marker=marker,ms=4)
    c.set(xlim=(-2,44),ylim=(23,32),xlabel="Fine aggregate replaced by volume (%)",
          ylabel="28-day cube strength (MPa)",xticks=[0,10,20,30,40])
    c.text(1.1,28.25,"28 MPa screen",color=TEAL,fontsize=8)
    panel(d,"d","Strength–dose trade-off")
    d.axhspan(28,32,color="#E6F6EF",zorder=0)
    d.axhline(28,linestyle="--",lw=.8,color=TEAL)
    for name,(color,marker) in styles.items():
        z=table[(table.material==name)&(table.volume_replacement>0)]
        d.scatter(z.waste_aggregate_kg_m3,z.strength_28d_mpa,color=color,marker=marker,s=26,zorder=2)
        front=z[z.pareto_28_mpa]
        d.plot(front.waste_aggregate_kg_m3,front.strength_28d_mpa,ls=":",color=color,lw=1.35)
        for _,row in front.iterrows():
            p=int(round(row.volume_replacement*100))
            d.annotate(f"{p} vol.% copper slag",(row.waste_aggregate_kg_m3,row.strength_28d_mpa),
                       xytext=(-6,8 if p==30 else -8),textcoords="offset points",ha="right",
                       va="bottom" if p==30 else "top",
                       color=color,fontsize=7.8)
    d.set(xlim=(105,375),ylim=(23,32),xlabel="Slag fine aggregate (kg/m³)",
          ylabel="28-day cube strength (MPa)")
    export(fig,"Fig11_density_aware_case",[dst,prop_path],
           "Fig. 11 | Material-density-aware screening of equal-volume fine-aggregate alternatives. (a) Measured particle densities from Zhang et al. (2024). (b) Density-based mass fractions and fractions calculated from the published dosages. (c) Published 28-day means for 100 mm cubes, three per group. (d) Strength versus waste dose; the two nondominated alternatives lie above the illustrative 28 MPa threshold. Iron sand is shown only as a density reference. Specimen-level strength dispersion was unavailable. Source: doi:10.3390/buildings14082548, Section 2.1, Tables 3–4, Section 3.3 and Fig. 12.")
    

if __name__=="__main__":
    plot()
