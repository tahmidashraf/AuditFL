"""NSL-KDD loading & preprocessing for binary intrusion detection (normal vs attack)."""
import numpy as np, pandas as pd

COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
"wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
"root_shell","su_attempted","num_root","num_file_creations","num_shells","num_access_files",
"num_outbound_cmds","is_host_login","is_guest_login","count","srv_count","serror_rate",
"srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
"srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
"dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
"dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate",
"dst_host_srv_rerror_rate","label","difficulty"]
CAT = ["protocol_type","service","flag"]
NUM = [c for c in COLS if c not in CAT+["label","difficulty"]]

def load(train_path, test_path):
    tr = pd.read_csv(train_path, names=COLS); te = pd.read_csv(test_path, names=COLS)
    ytr = (tr["label"]!="normal").astype(int).values
    yte = (te["label"]!="normal").astype(int).values
    full = pd.concat([tr[CAT], te[CAT]], axis=0)
    dummies = pd.get_dummies(full, columns=CAT)
    Xtr_cat = dummies.iloc[:len(tr)].values.astype(np.float32)
    Xte_cat = dummies.iloc[len(tr):].values.astype(np.float32)
    Xtr_num = tr[NUM].values.astype(np.float32); Xte_num = te[NUM].values.astype(np.float32)
    mu = Xtr_num.mean(0); sd = Xtr_num.std(0); sd[sd==0]=1.0
    Xtr_num = (Xtr_num-mu)/sd; Xte_num = (Xte_num-mu)/sd
    Xtr = np.hstack([Xtr_num, Xtr_cat]).astype(np.float32)
    Xte = np.hstack([Xte_num, Xte_cat]).astype(np.float32)
    return Xtr, ytr, Xte, yte

if __name__=="__main__":
    Xtr,ytr,Xte,yte = load("data/KDDTrain.txt","data/KDDTest.txt")
    print("Xtr",Xtr.shape,"Xte",Xte.shape)
    print("train attack ratio %.3f  test attack ratio %.3f"%(ytr.mean(),yte.mean()))
    print("any nan:", np.isnan(Xtr).any(), np.isnan(Xte).any())
