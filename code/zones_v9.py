"""Derived analysis (no new data): LLM errors inside the zone where the two references agree (191 of 257) versus the zone where they disagree (66).
Inputs are the numbers of Table 7 and Table 6 of the manuscript (flag rate, kappa vs council, kappa vs table, equals council / table among 66).
errors vs reference R on all 257 = (1 - po) * 257, with po = kappa * (1 - pe) + pe, pe from the flag rates. In the disagreement zone every label is wrong against exactly one reference
(errors vs table = labels equal to council, errors vs council = labels equal to table), so errors in the agreement zone X = E_table - equals_council = E_council - equals_table."""
import json
N=257; fl_c=88/N; fl_t=46/N; A=191; D=66
rows={"A1":(0.191,0.507,0.729,18,48),"A2":(0.183,0.485,0.698,18,48),"A3":(0.187,0.535,0.635,23,43),"G1":(0.202,0.540,0.698,21,45),"G2":(0.183,0.465,0.724,16,50),"G3":(0.191,0.526,0.651,22,44),
      "I1":(0.195,0.499,0.667,20,46),"I2":(0.195,0.518,0.693,20,46),"CODE":(0.195,0.518,0.718,19,47),"CL1":(0.148,0.440,0.687,16,50),"CL3":(0.187,0.418,0.662,16,50)}
def err(q,k,r):
    pe=q*r+(1-q)*(1-r); po=k*(1-pe)+pe; return (1-po)*N
out={}
for n,(q,kc,kt,eqc,eqt) in rows.items():
    Et=err(q,kt,fl_t); Ec=err(q,kc,fl_c); X1=Et-eqc; X2=Ec-eqt
    out[n]={"E_table":round(Et,1),"E_council":round(Ec,1),"X_from_table":round(X1,1),"X_from_council":round(X2,1),"X_mean":round((X1+X2)/2,1),"err_rate_agree_zone":round((X1+X2)/2/A,4),"share_of_disagree_zone_wrong_vs_table":round(eqc/D,3)}
    print(n,out[n])
json.dump(out,open("zona_acuan_v9.json","w"),indent=1)
