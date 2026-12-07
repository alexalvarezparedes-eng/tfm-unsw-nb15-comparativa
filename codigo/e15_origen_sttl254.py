"""E15 (pendiente de ejecutar: requiere los ficheros completos de UNSW-NB15, no incluidos en las particiones oficiales).
Comprueba el origen de los flujos normales de la prueba oficial con sttl = 254, la explicación alternativa del
apartado 6.4 (tráfico de ataque mal etiquetado frente a desplazamiento real).

Entradas (carpeta UNSW_FULL): UNSW-NB15_1.csv ... UNSW-NB15_4.csv (sin cabecera, 49 columnas) y UNSW-NB15_GT.csv
(tabla de verdad del generador), descargables de https://research.unsw.edu.au/projects/unsw-nb15-dataset.

Procedimiento:
1. Empareja cada flujo de la prueba oficial con los registros completos mediante una clave de atributos que no
   cambian entre ambas versiones (proto, state, sbytes, dbytes, sttl, dttl, spkts, dpkts, swin, dwin, stcpb, dtcpb,
   smean, dmean). Los números de secuencia TCP iniciales (stcpb, dtcpb) hacen la clave casi única en TCP.
2. Para los flujos normales con sttl = 254 emparejados de forma única, recupera srcip, dstip, puertos y tiempos.
3. Informa de la distribución de redes de origen y destino, y de cuántos coinciden con un evento de ataque de la tabla
   de verdad (misma 5-tupla e intervalo temporal solapado).
Salida: e15.json en UNSW_RES. ESTE SCRIPT NO SE HA EJECUTADO: revise el emparejamiento antes de citar cifras."""
import os, json, numpy as np, pandas as pd
from common import load_raw

FULL = os.environ.get("UNSW_FULL", "/home/claude/data/full")
RES = os.environ.get("UNSW_RES", "/home/claude/res")
COLS = ["srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss",
        "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb", "smean", "dmean", "trans_depth",
        "response_body_len", "sjit", "djit", "stime", "ltime", "sinpkt", "dinpkt", "tcprtt", "synack", "ackdat",
        "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst",
        "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label"]
KEY = ["proto", "state", "sbytes", "dbytes", "sttl", "dttl", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb", "smean", "dmean"]

full = pd.concat([pd.read_csv(f"{FULL}/UNSW-NB15_{i}.csv", header=None, names=COLS, low_memory=False) for i in range(1, 5)],
                 ignore_index=True)
full["attack_cat"] = full["attack_cat"].fillna("Normal").astype(str).str.strip().replace({"Backdoors": "Backdoor", "": "Normal"})
for c in KEY:
    if c not in ("proto", "state"): full[c] = pd.to_numeric(full[c], errors="coerce")
full["proto"] = full["proto"].astype(str).str.strip(); full["state"] = full["state"].astype(str).str.strip()

_, te = load_raw()
sel = te[(te.attack_cat == "Normal") & (te.sttl == 254)].copy()
sel["proto"] = sel["proto"].astype(str).str.strip(); sel["state"] = sel["state"].astype(str).str.strip()
cand = full[full.sttl == 254]
m = sel.reset_index().merge(cand, on=KEY, how="left", suffixes=("", "_full"))
nmatch = m.groupby("index")["srcip"].nunique()
uniq = nmatch[nmatch == 1].index
mu = m[m["index"].isin(uniq)].drop_duplicates("index")
out = {"n_normales_sttl254_prueba": int(len(sel)), "emparejados": int((nmatch > 0).sum()), "emparejados_unicos": int(len(uniq)),
       "etiqueta_en_ficheros_completos": mu["attack_cat_full"].value_counts().to_dict() if "attack_cat_full" in mu else {},
       "red_origen_/24": mu["srcip"].astype(str).str.rsplit(".", n=1).str[0].value_counts().head(10).to_dict(),
       "red_destino_/24": mu["dstip"].astype(str).str.rsplit(".", n=1).str[0].value_counts().head(10).to_dict()}

gt = pd.read_csv(f"{FULL}/UNSW-NB15_GT.csv")
gt.columns = [c.strip().lower() for c in gt.columns]
src, dst = "source ip", "destination ip"
if src in gt and dst in gt:
    g = gt[[c for c in ["start time", "last time", "protocol", src, "source port", dst, "destination port", "attack category"] if c in gt]]
    mm = mu.merge(g, left_on=["srcip", "dstip"], right_on=[src, dst], how="inner")
    if "start time" in mm and "last time" in mm:
        mm = mm[(pd.to_numeric(mm["stime"], errors="coerce") <= pd.to_numeric(mm["last time"], errors="coerce")) &
                (pd.to_numeric(mm["ltime"], errors="coerce") >= pd.to_numeric(mm["start time"], errors="coerce"))]
    out["coinciden_con_evento_GT"] = int(mm["index"].nunique())
    out["categorias_GT"] = mm.drop_duplicates("index")["attack category"].value_counts().to_dict() if "attack category" in mm else {}
json.dump(out, open(f"{RES}/e15.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
