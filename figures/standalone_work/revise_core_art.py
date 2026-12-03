from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
MODEL=ROOT/"analysis"/"results"
OUT=ROOT/"新版独立子图_PNG"
mpl.rcParams.update({"font.family":"Times New Roman","font.weight":"bold",
    "axes.labelweight":"bold","font.size":9.5,"axes.labelsize":9.5,
    "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.78,
    "legend.frameon":False,"legend.fontsize":8.0,"grid.linewidth":.55,
    "grid.color":"#DCE6F5","savefig.facecolor":"white"})
BLUE="#164AC9"; CYAN="#007F8B"; ROSE="#CC2852"; ORANGE="#D66B0D"
GRAY="#455472"; LIGHT="#E9F0FC"; NAVY="#142644"; GREEN="#006F67"
COLORS=[GRAY,ORANGE,BLUE,GREEN]
MARKS=["o","^","s","D"]


def save(fig,name):
    for artist in fig.findobj(mpl.text.Text):
        artist.set_fontfamily("Times New Roman")
        artist.set_fontweight("bold")
    fig.savefig(OUT/f"{name}.png",dpi=600,bbox_inches="tight",pad_inches=.065)
    plt.close(fig)


def axis(w=3.32,h=2.66):
    return plt.subplots(figsize=(w,h),constrained_layout=True)


def data_figure():
    df=pd.read_csv(ROOT/"data"/"uci_yeh.csv")
    total=df.cement+df.slag+df.fly_ash
    flags=[(df.fly_ash==0)&(df.slag==0),(df.fly_ash>0)&(df.slag==0),
           (df.fly_ash==0)&(df.slag>0),(df.fly_ash>0)&(df.slag>0)]
    names=["Portland cement","Fly ash","GGBFS","Fly ash + GGBFS"]
    for panel,xx,yy in [("a",df.age,df.strength),("b",df.water/total,100*(df.slag+df.fly_ash)/total)]:
        f,a=axis(3.32,2.54)
        for mask,name,col,marker in zip(flags,names,COLORS,MARKS):
            a.scatter(xx[mask],yy[mask],label=name,color=col,marker=marker,
                      s=29,alpha=.56,edgecolors="white",linewidths=.28,zorder=3)
        if panel=="a":
            a.set(xscale="log",xlabel="Curing age (d)",ylabel="Compressive strength (MPa)",
                  ylim=(0,109),xticks=[1,3,7,28,90,365])
            a.xaxis.set_major_formatter(ScalarFormatter())
            a.legend(loc="upper left",ncol=2,handletextpad=.23,columnspacing=.72)
        else:
            a.set(xlabel="Water-to-binder mass ratio",ylabel="SCM share of binder (%)",ylim=(-3,92))
            a.legend(loc="upper right",ncol=2,handletextpad=.23,columnspacing=.62)
        a.grid(axis="y")
        a.set_axisbelow(True)
        save(f,"Fig01_"+panel)


def prediction_figure():
    split=pd.read_csv(MODEL/"leakage_audit.csv")
    f,a=axis(2.40,2.68)
    data=split.pivot(index="repeat",columns="scheme",values="rmse")[["by_row","by_mix"]]
    for v in data.to_numpy():
        a.plot([0,1],v,linewidth=.8,color="#B9C9E7",zorder=2)
        a.scatter([0,1],v,s=25,color=[CYAN,BLUE],alpha=.76,edgecolor="white",linewidth=.45,zorder=3)
    y=data.mean().to_numpy()
    a.plot([0,1],y,color=NAVY,linewidth=1.45,zorder=4)
    a.scatter([0,1],y,s=58,color=NAVY,edgecolor="white",linewidth=.8,zorder=5,label="Mean")
    a.set(xlim=(-.28,1.27),xticks=[0,1],xticklabels=["By row","By recipe"],
          ylabel="RF test RMSE (MPa)")
    a.grid(axis="y");a.set_axisbelow(True)
    a.legend(loc="upper left",handletextpad=.25)
    save(f,"Fig03_a")

    f,a=axis(2.52,2.68)
    data=pd.read_csv(MODEL/"predictions.csv")
    a.plot([0,90],[0,90],linestyle="--",lw=.9,color=GRAY,zorder=1)
    for grp,n,col,marker in zip(["Portland only","Fly ash only","Slag only","Ternary"],
                                ["Cement","Fly ash","GGBFS","FA + GGBFS"],COLORS,MARKS):
        s=data[data.regime==grp]
        a.scatter(s.strength,s.DynamicContext,label=n,c=col,marker=marker,
                  s=24,edgecolor="white",linewidth=.3,alpha=.67,zorder=3)
    a.set(xlim=(0,92),ylim=(0,105),xticks=[0,30,60,90],yticks=[0,30,60,90],
          xlabel="Measured strength (MPa)",ylabel="Predicted strength (MPa)")
    a.legend(loc="upper left",ncol=2,handlelength=.7,handletextpad=.28,columnspacing=.54,
             borderaxespad=.35,labelspacing=.25,fontsize=7.8)
    save(f,"Fig03_b")

    f,a=axis(2.49,2.68)
    boot=pd.read_csv(MODEL/"paired_bootstrap.csv").set_index("comparator")
    z=boot.loc[["ExtraTrees","FixedWeight","RSK"]]
    y=np.arange(len(z))
    a.axvspan(-.42,0,color="#E4F3F2",zorder=0)
    a.axvspan(0,.68,color="#FCEBED",zorder=0)
    a.axvline(0,color=GRAY,linestyle="--",lw=.95,zorder=1)
    for i,(_,row) in enumerate(z.iterrows()):
        color=CYAN if row.delta_mae<0 else ROSE
        a.errorbar(row.delta_mae,i,
                   xerr=[[row.delta_mae-row.ci95_low],[row.ci95_high-row.delta_mae]],
                   color=color,fmt="o",ms=6,mec="white",mew=.75,capsize=3,lw=1.45,zorder=3)
    a.set(xlim=(-.4,.68),ylim=(-.62,2.61),yticks=y,
          yticklabels=["ExtraTrees","Fixed weights","RSK"],xticks=[-.4,0,.4],
          xlabel="Paired difference in MAE (MPa)")
    a.grid(axis="y",zorder=1)
    save(f,"Fig03_c")


def composition_figure():
    yeh=pd.read_csv(ROOT/"data"/"uci_yeh.csv")
    external=pd.read_csv(MODEL/"external_predictions.csv")
    runs=pd.read_csv(MODEL/"transfer.csv")
    recipes=["cement","slag","fly_ash","water","superplasticizer","coarse_aggregate","fine_aggregate"]
    f,a=axis(3.28,2.76)
    h=np.sqrt(3)/2
    v=np.array([[.5,h],[0,0],[1,0]])
    a.fill(*v.T,facecolor="#F4F8FF",zorder=0)
    for t in np.arange(.2,1,.2):
        for i in range(3):
            ends=v[i]*t+v[[j for j in range(3) if j!=i]]*(1-t)
            a.plot(*ends.T,color="#CDDDF5",lw=.65,zorder=1)
    a.plot(*v[[0,1,2,0]].T,color=NAVY,lw=.95,zorder=2)
    for table,label,col,marker in [(external,"Liu external",ROSE,"o"),(yeh,"Yeh",CYAN,"s")]:
        parts=table.drop_duplicates(recipes)[["cement","fly_ash","slag"]].to_numpy(float)
        loc=parts/parts.sum(axis=1,keepdims=True)@v
        a.scatter(*loc.T,color=col,label=label,marker=marker,
                  s=24,alpha=.55,edgecolor="white",linewidth=.28,zorder=3)
    a.set(xlim=(-.1,1.1),ylim=(-.16,1.0),aspect="equal")
    a.set_axis_off()
    a.text(.5,h+.046,"Cement",ha="center")
    a.text(0,-.047,"Fly ash",ha="center",va="top")
    a.text(1,-.047,"GGBFS",ha="center",va="top")
    a.legend(loc="lower center",bbox_to_anchor=(.5,-.018),ncol=2,columnspacing=1.1,handletextpad=.26)
    save(f,"Fig05_a")

    f,a=axis(3.28,2.76)
    shots=[5,10,20,40]
    values=[]
    for case in ["Fly ash presence withheld","Slag presence withheld","Ternary combinations withheld"]:
        z=runs[runs.scenario==case]
        ref=z.loc[z.method=="Source-only GBDT","mae"].iloc[0]
        values.append((z[z.method=="Direct pooling GBDT"].groupby("shots").mae.median().loc[shots]-ref).to_numpy())
    mat=np.asarray(values)
    cmap=LinearSegmentedColormap.from_list("shift",["#006765","#63BAA6","#F8F8F2","#F1B270","#B54413"])
    im=a.imshow(mat,aspect="auto",cmap=cmap,norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1))
    for (i,j),val in np.ndenumerate(mat):
        a.text(j,i,f"{val:+.2f}",ha="center",va="center",color="white" if abs(val)>.64 else NAVY)
    a.set(xticks=range(4),xticklabels=shots,yticks=range(3),yticklabels=["Fly ash","GGBFS","Combined"],
          xlabel="Labeled target recipes")
    a.tick_params(length=0)
    a.set_xticks(np.arange(-.5,4),minor=True)
    a.set_yticks(np.arange(-.5,3),minor=True)
    a.grid(which="minor",color="white",linewidth=1.1)
    for spine in a.spines.values():
        spine.set_visible(False)
    cb=f.colorbar(im,ax=a,orientation="horizontal",pad=.21,shrink=.92,ticks=[-1,-.5,0,.5,1])
    cb.set_label("Pooled − source-only MAE (MPa)")
    save(f,"Fig05_b")


def density_figure():
    df=pd.read_csv(MODEL/"aggregate_density_case.csv")
    props=pd.read_csv(ROOT/"data"/"processed"/"aggregate_material_properties.csv").set_index("original_material_label")
    f,a=axis()
    q=props.loc[["River sand","CS","SS fine","IS"],"particle_density_kg_m3"].to_numpy()
    colors=[GRAY,ROSE,BLUE,CYAN]
    a.axvline(q[0],color=NAVY,linestyle="--",lw=1)
    bars=a.barh(range(4),q,color=colors,height=.59,zorder=3)
    a.bar_label(bars,labels=[f"{int(x):,}" for x in q],padding=4,fontsize=8)
    a.set(yticks=range(4),yticklabels=["River sand","Copper slag","Steel slag","Iron sand"],
          xlabel="Particle density (kg/m³)",xlim=(0,5200))
    a.invert_yaxis();a.grid(axis="x");a.set_axisbelow(True)
    save(f,"Fig14_a")

    f,a=axis()
    pairs=df[(df.volume_replacement>0)].pivot(index="volume_replacement",columns="material",
                                              values="reported_mass_fraction")*100
    ix=np.arange(len(pairs))
    for shift,col,key in [(-.16,ROSE,"Copper slag"),(.16,BLUE,"Steel slag")]:
        bars=a.bar(ix+shift,pairs[key],width=.29,color=col,label=key,zorder=3)
        a.bar_label(bars,labels=[f"{y:.1f}" for y in pairs[key]],fontsize=7.5,padding=3)
    a.scatter(ix,100*pairs.index,marker="D",s=23,color=NAVY,edgecolors="white",
              lw=.45,zorder=5,label="Volume share")
    a.set(xticks=ix,xticklabels=[f"{x:.0%}" for x in pairs.index],
          xlabel="Fine aggregate replaced by volume",ylabel="Share of fine aggregate (%)",ylim=(0,64))
    a.legend(loc="upper left",ncol=2,handletextpad=.38,columnspacing=.65)
    a.grid(axis="y");a.set_axisbelow(True)
    save(f,"Fig14_b")

    f,a=axis()
    matrix=df.pivot(index="material",columns="volume_replacement",values="strength_28d_mpa")
    cmap=LinearSegmentedColormap.from_list("strength",["#CC2F52","#F6D5CF","#F4F8FC","#87BFDE","#1550BA"])
    im=a.imshow(matrix.to_numpy(),aspect="auto",cmap=cmap,
                norm=TwoSlopeNorm(vmin=24,vcenter=28,vmax=31))
    for (i,j),y in np.ndenumerate(matrix.to_numpy()):
        a.text(j,i,f"{y:.1f}",ha="center",va="center",color="white" if y<=25 or y>=29.7 else NAVY)
    a.set(xticks=range(4),xticklabels=[f"{x:.0%}" for x in matrix.columns],
          yticks=range(2),yticklabels=matrix.index,xlabel="Volume replacement")
    a.set_xticks(np.arange(-.5,4),minor=True);a.set_yticks(np.arange(-.5,2),minor=True)
    a.grid(which="minor",color="white",linewidth=1);a.tick_params(which="both",length=0)
    cb=f.colorbar(im,ax=a,orientation="horizontal",pad=.23,ticks=[24,26,28,30])
    cb.set_label("28-day cube strength (MPa)")
    save(f,"Fig14_c")

    fig=plt.figure(figsize=(3.71,2.86),constrained_layout=True)
    g=fig.add_gridspec(1,2,width_ratios=[1.00,1.0])
    a,b=fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1])
    rows=df[df.volume_replacement>0].sort_values(["material","volume_replacement"]).reset_index(drop=True)
    yy=np.arange(len(rows))
    pal=[ROSE if name=="Copper slag" else BLUE for name in rows.material]
    bars=a.barh(yy,rows.waste_aggregate_kg_m3,color=pal,height=.48,zorder=3)
    a.bar_label(bars,labels=[str(int(y)) for y in rows.waste_aggregate_kg_m3],fontsize=7.4,padding=2)
    margin=rows.strength_28d_mpa-28
    b.axvspan(0,3.35,color="#E3F7F0",zorder=0)
    b.axvline(0,color=NAVY,linestyle="--",lw=.9,zorder=2)
    for y,row,col,delta in zip(yy,rows.itertuples(),pal,margin):
        b.barh(y,delta,height=.48,color=col,alpha=.96 if row.pareto_28_mpa else .4,zorder=3)
        b.text(delta+(.10 if delta>=0 else -.10),y,f"{delta:+.1f}",
               va="center",ha="left" if delta>=0 else "right",fontsize=7.4,color=NAVY)
    labels=[f"{'Cu' if n=='Copper slag' else 'Steel'}  {x:.0%}"
            for n,x in zip(rows.material,rows.volume_replacement)]
    a.set(yticks=yy,yticklabels=labels,xlim=(0,430),xticks=[0,200,400],xlabel="Slag (kg/m³)")
    b.set(yticks=yy,yticklabels=[],xlim=(-2.50,3.6),xticks=[-2,0,2],xlabel="Margin vs 28 MPa")
    for q in [a,b]:
        q.set_ylim(5.66,-.66);q.grid(axis="x");q.set_axisbelow(True)
    save(fig,"Fig14_d")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    data_figure()
    prediction_figure()
    composition_figure()
    density_figure()
