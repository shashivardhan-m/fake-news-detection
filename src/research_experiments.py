"""Reproducible research experiments. Demo files are deliberately not accepted."""
import argparse
import json
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score, log_loss)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from preprocessing import strip_publisher_artifacts
from research_data import digest, identity, normalize, SCHEMA

SEEDS = [42, 123, 202, 314, 2026]
SPLITS = ["random", "temporal", "publisher", "event"]
MODELS = ["lr", "svm", "rf", "gb", "ensemble"]
PARTS = ["train", "calibration", "validation", "test"]


class Blocked(ValueError):
    """A protocol cannot be demonstrated with available data."""


def load_prepared(directory, manifest, key):
    if key not in manifest:
        raise Blocked(f"{key} not present in prepared manifest")
    file = directory / (key + ".csv")
    if digest(file) != manifest[key]["prepared_sha256"]:
        raise Blocked(f"{key} hash mismatch; prepare the dataset again")
    frame = pd.read_csv(file, keep_default_na=False, dtype={"id": str, "date": str})
    if (not set(SCHEMA) <= set(frame.columns) or frame.id.duplicated().any()
            or frame.duplicate_group.duplicated().any() or set(frame.label) != {0, 1}
            or frame.text.str.strip().eq("").any()):
        raise Blocked(f"Invalid prepared {key} schema or duplicates")
    if key == "isot" and (len(frame) < 1000 or manifest[key].get("raw_counts") != {"True.csv": 21417, "Fake.csv": 23481}):
        raise Blocked("Full ISOT corpus is required; demo fixtures are not research input")
    if key != "isot" and not 500 <= len(frame) <= 1000:
        raise Blocked("External benchmark must contain 500–1000 unique records")
    return frame


def split_frame(df, mode, seed):
    idx = np.arange(len(df))
    group_col = {"publisher": "publisher", "event": "event_id"}.get(mode)
    if group_col:
        if df[group_col].str.strip().eq("").any() or df[group_col].nunique() < 4:
            raise Blocked(f"Missing or insufficient {group_col} metadata")
        # Normalize case and whitespace, but never infer missing publisher/event IDs.
        groups = df[group_col].str.strip().str.casefold().to_numpy()
        for attempt in range(50):
            try:
                remaining, test = _group_split(idx, groups, .2, seed + attempt * 3)
                remaining, val = _group_split(remaining, groups, .125, seed + attempt * 3 + 1)
                train, cal = _group_split(remaining, groups, 1/7, seed + attempt * 3 + 2)
                parts = dict(zip(PARTS, [train, cal, val, test]))
                verify_split(df, parts, group_col)
                return parts
            except (ValueError, Blocked):
                continue
        raise Blocked(f"No valid four-way group split for {group_col} with both labels per subset")
    if mode == "temporal":
        if df.date.str.strip().eq("").any():
            raise Blocked("Missing date metadata; temporal protocol cannot safely order every record")
        counts = df.groupby("date").size().sort_index()
        days = counts.index.to_numpy()
        boundaries = [int(np.searchsorted(counts.cumsum().to_numpy(), len(df)*q, side="left"))+1 for q in (.6,.7,.8)]
        if len(set(boundaries)) != 3 or boundaries[-1] >= len(days):
            raise Blocked("Insufficient distinct date buckets for temporal split")
        parts = {name: idx[df.date.isin(group)] for name, group in zip(PARTS, np.split(days,boundaries))}
    elif mode == "random":
        remaining, test = train_test_split(idx, test_size=.2, stratify=df.label, random_state=seed)
        remaining, val = train_test_split(remaining, test_size=.125, stratify=df.label.iloc[remaining], random_state=seed+1)
        train, cal = train_test_split(remaining, test_size=1/7, stratify=df.label.iloc[remaining], random_state=seed+2)
        parts = dict(zip(PARTS, [train,cal,val,test]))
    else:
        raise ValueError("Unknown split protocol")
    verify_split(df, parts)
    return parts


def _group_split(idx, groups, fraction, seed):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(idx, groups=groups[idx]))
    return idx[a], idx[b]


def verify_split(df, parts, group_col=None):
    combined = np.concatenate(list(parts.values()))
    if len(combined) != len(df) or len(np.unique(combined)) != len(df) or set(combined) != set(range(len(df))):
        raise Blocked("Split indices overlap or omit input rows")
    for col in ["duplicate_group"] + ([group_col] if group_col else []):
        sets = [set(df.iloc[i][col].str.strip().str.casefold()) for i in parts.values()]
        if sum(map(len, sets)) != len(set.union(*sets)):
            raise Blocked(f"{col} crosses split boundaries")
    if any(set(df.iloc[i].label) != {0,1} for i in parts.values()):
        raise Blocked("Every subset must contain both labels")


def prepare_text(text):
    return strip_publisher_artifacts(str(text))


def make_model(name, seed):
    estimators = {
        "lr": LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed),
        "svm": LinearSVC(class_weight="balanced", random_state=seed),
        "rf": RandomForestClassifier(n_estimators=100, max_depth=25, min_samples_leaf=2,
                                     n_jobs=1, class_weight="balanced", random_state=seed),
        "gb": GradientBoostingClassifier(n_estimators=75, max_depth=3, random_state=seed),
    }
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=20000,
                                         sublinear_tf=True, strip_accents="unicode"), estimators[name])


def score(model, texts):
    """Common signed score: decision margin or log-odds of class 1."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(texts)).reshape(-1)
    p = []
    for offset in range(0,len(texts),128):
        p.extend(model.predict_proba(texts[offset:offset+128])[:,1])
    return logit(np.clip(p, 1e-6, 1-1e-6))


def fit_calibrator(margins, y):
    return LogisticRegression(C=1.0, max_iter=1000).fit(np.asarray(margins).reshape(-1,1),y)


def calibrated(calibrator, margins):
    return calibrator.predict_proba(np.asarray(margins).reshape(-1,1))[:,1]


def ece(y, p):
    # Positive-class probability calibration in ten equal-width bins.
    bins = np.minimum((p*10).astype(int),9)
    return float(sum(np.sum(bins==i)/len(y) * abs(y[bins==i].mean()-p[bins==i].mean())
                     for i in range(10) if np.any(bins==i)))


def metrics(y, p, seed):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= .5).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    acc = accuracy_score(y,pred)
    n = len(y)
    z = 1.95996398454
    center = (acc+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt((acc*(1-acc)+z*z/(4*n))/n)/(1+z*z/n)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(200):
        ids = np.concatenate([rng.choice(np.flatnonzero(y==lab), size=(y==lab).sum(), replace=True) for lab in (0,1)])
        samples.append(f1_score(y[ids],pred[ids],labels=[0,1],average="macro",zero_division=0))
    return {"n": n, "accuracy": float(acc), "accuracy_wilson_95":[max(0.,center-half),min(1.,center+half)],
            "macro_f1": float(f1_score(y,pred,labels=[0,1],average="macro",zero_division=0)),
            "macro_f1_stratified_bootstrap_95": np.quantile(samples,[.025,.975]).tolist(),
            "class_metrics": {str(i): {"precision":float(precision[i]),"recall":float(recall[i]),
                              "f1":float(f1[i]),"support":int(support[i])} for i in (0,1)},
            "roc_auc": float(roc_auc_score(y,p)) if len(set(y))==2 else None,
            "brier": float(brier_score_loss(y,p)), "log_loss":float(log_loss(y,p,labels=[0,1])),
            "ece_10_bins": ece(y,p), "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}


def selective(y,p,threshold,ood=None):
    pred = p >= .5
    accepted = np.maximum(p,1-p) >= threshold
    if ood is not None:
        accepted &= ~np.asarray(ood,dtype=bool)
    return {"threshold":float(threshold),"coverage":float(accepted.mean()),"accepted":int(accepted.sum()),
            "selective_accuracy":float(np.mean(pred[accepted] == y[accepted])) if accepted.any() else None}


def choose_threshold(p, target=.8):
    # Target coverage is fixed in advance, not optimized on the test labels.
    return float(np.quantile(np.maximum(p,1-p),1-target))


def fit_base(name, texts, labels, seed, epochs, revision):
    if name in MODELS[:-1]:
        return make_model(name,seed).fit(texts,labels)
    if name in {"lstm","custom_transformer"}:
        from deep_learning import LSTMModel, TransformerModel
        model = LSTMModel() if name == "lstm" else TransformerModel()
        return model.fit(texts,labels,validation_split=0,epochs=epochs,random_state=seed,verbose=False)
    if name == "distilbert":
        from research_neural import PretrainedClassifier
        return PretrainedClassifier(revision=revision,epochs=epochs,seed=seed).fit(texts,labels)
    raise ValueError(f"Unknown model: {name}")


def evaluate_protocol(df, externals, mode, seed, args, run_dir):
    excluded_missing_dates = 0
    if mode == "temporal":
        excluded_missing_dates = int(df.date.str.strip().eq("").sum())
        df = df[df.date.str.strip().ne("")].reset_index(drop=True)
        if len(df)<100 or df.label.nunique()!=2:
            raise Blocked("Insufficient date-complete records")
    parts = split_frame(df,mode,seed)
    text = {k: [prepare_text(t) for t in df.iloc[v].text] for k,v in parts.items()}
    labels = {k: df.iloc[v].label.to_numpy() for k,v in parts.items()}
    entry = {"mode":mode,"seed":seed,"excluded_missing_dates":excluded_missing_dates,"split_sizes":{k:len(v) for k,v in parts.items()},"models":{}}
    run_dir.mkdir(parents=True, exist_ok=False)
    pd.concat([pd.DataFrame({"id":df.iloc[v].id,"partition":k}) for k,v in parts.items()]).to_csv(run_dir/"split_ids.csv",index=False)
    fitted, calibrators = {}, {}
    names = list(dict.fromkeys(args.models + (MODELS[:-1] if "ensemble" in args.models else [])))
    for name in names:
        if name == "ensemble":
            continue
        print(f"{mode} seed={seed} fitting {name}",flush=True)
        fitted[name] = fit_base(name,text["train"],labels["train"],seed,args.epochs,args.transformer_revision)
        calibrators[name] = fit_calibrator(score(fitted[name],text["calibration"]),labels["calibration"])

    def probabilities(name, values):
        if name == "ensemble":
            return np.mean([probabilities(m,values) for m in MODELS[:-1]],axis=0)
        return calibrated(calibrators[name],score(fitted[name],values))

    val_scores = {}
    for name in args.models:
        p = probabilities(name,text["validation"])
        val_scores[name] = f1_score(labels["validation"],p>=.5,average="macro",zero_division=0)
    selected = max(args.models,key=lambda n:(val_scores[n],-args.models.index(n)))
    entry["selected_on_validation"] = selected
    predictions = []
    # Train-only vocabulary and a fixed validation quantile; a lexical novelty
    # diagnostic, not a reliable semantic out-of-distribution detector.
    vocabulary = set(word for t in text["train"] for word in normalize(t).split())
    def novelty(values):
        tokens = [normalize(t).split() for t in values]
        return np.array([sum(w not in vocabulary for w in words)/len(words) if words else 1. for words in tokens])
    novelty_threshold = float(np.quantile(novelty(text["validation"]),.95))
    test_novelty = novelty(text["test"])
    test_ood = test_novelty > novelty_threshold
    entry["lexical_novelty"] = {"validation_p95_threshold":novelty_threshold,
                                "test_flag_rate":float(test_ood.mean()),
                                "note":"Lexical novelty proxy, not semantic OOD detection."}
    for name in args.models:
        v, t = probabilities(name,text["validation"]), probabilities(name,text["test"])
        threshold = choose_threshold(v)
        report = {"validation_macro_f1":float(val_scores[name]),"test":metrics(labels["test"],t,seed),
                  "selective":selective(labels["test"],t,threshold),
                  "selective_with_novelty":selective(labels["test"],t,threshold,test_ood),
                  "risk_coverage":[selective(labels["test"],t,x) for x in (.5,.6,.7,.8,.9,.95)]}
        if name != "ensemble" and hasattr(fitted[name], "predict_proba"):
            raw = expit(score(fitted[name],text["test"]))
            report["uncalibrated_test"] = metrics(labels["test"],raw,seed)
        entry["models"][name] = report
        for i, y, prob, ood in zip(parts["test"],labels["test"],t,test_ood):
            predictions.append({"dataset":"isot","id":df.id.iloc[i],"model":name,"label":int(y),
                                "p_class1":float(prob),"lexical_ood":bool(ood),"abstain":bool(max(prob,1-prob)<threshold or ood)})
    threshold = choose_threshold(probabilities(selected,text["validation"]))
    entry["external_selected_model"] = {}
    for key, other in externals.items():
        if other.empty or other.label.nunique()!=2:
            entry["external_selected_model"][key] = {"status":"BLOCKED","reason":"Insufficient non-overlapping classes"}
            continue
        values = [prepare_text(t) for t in other.text]
        vals = probabilities(selected,values)
        other_ood = novelty(values)>novelty_threshold
        entry["external_selected_model"][key] = {
            "task": "claim-only transfer" if key=="claims" else "article transfer; user-attested reviews",
            "metrics":metrics(other.label.to_numpy(),vals,seed),
            "selective":selective(other.label.to_numpy(),vals,threshold),
            "lexical_novelty_flag_rate":float(other_ood.mean()),
            "selective_with_novelty":selective(other.label.to_numpy(),vals,threshold,other_ood),
            "publisher_diagnostics":{str(pub):{"n":int(mask.sum()),"accuracy":float(np.mean((vals[mask]>=.5)==other.label.to_numpy()[mask]))} for pub in sorted(set(other.publisher)-{""}) if (mask:=other.publisher.to_numpy()==pub).sum()>=10},
            "risk_coverage":[selective(other.label.to_numpy(),vals,x) for x in (.5,.6,.7,.8,.9,.95)]}
        for i,y,prob,ood in zip(other.id,other.label,vals,other_ood):
            predictions.append({"dataset":key,"id":i,"model":selected,"label":int(y),
                                "p_class1":float(prob),"lexical_ood":bool(ood),"abstain":bool(max(prob,1-prob)<threshold or ood)})
    # Invariant source marker test; numerical change is sensitivity only, not a correctness test.
    original = text["test"][:200]
    base = probabilities(selected,original)
    marker = probabilities(selected,[prepare_text("WASHINGTON (Reuters) - "+s) for s in original])
    number_positions = [i for i,s in enumerate(original) if re.search(r"\b\d+\b",s)]
    numbers = [re.sub(r"\b\d+\b",lambda m: str(int(m.group())+1) if len(m.group())<12 else m.group(),original[i],count=1) for i in number_positions]
    negated = ["It is not true that "+s for s in original]
    negated_p = probabilities(selected,negated)
    entry["perturbations"] = {"negation_n":len(negated),
                              "negation_flip_rate":float(np.mean((base>=.5)!=(negated_p>=.5))),
                              "marker_n":len(original),"marker_flip_rate":float(np.mean((base>=.5)!=(marker>=.5))),
                              "marker_mean_probability_change":float(np.mean(abs(base-marker))),
                              "number_n":len(numbers),"number_flip_rate":float(np.mean((base[number_positions]>=.5)!=(probabilities(selected,numbers)>=.5))) if numbers else None,
                              "note":"Numerical and negation changes can change truth; no inherited labels or robustness accuracy."}
    paraphrases = getattr(args,"paraphrases",None)
    if paraphrases is None:
        entry["paraphrases"] = {"status":"BLOCKED","reason":"No human-reviewed label-preserving pairs supplied"}
    else:
        pairs = paraphrases[paraphrases.id.isin(df.iloc[parts["test"]].id)]
        if pairs.empty:
            entry["paraphrases"] = {"status":"BLOCKED","reason":"No reviewed pairs match this test split"}
        else:
            originals = df.set_index("id").loc[pairs.id].text
            a = probabilities(selected,[prepare_text(t) for t in originals])
            b = probabilities(selected,[prepare_text(t) for t in pairs.paraphrase])
            entry["paraphrases"] = {"n":len(pairs),"flip_rate":float(np.mean((a>=.5)!=(b>=.5))),
                                    "mean_probability_change":float(np.mean(abs(a-b))),
                                    "review_status":"user-attested label-preserving pairs"}
    pred_frame = pd.DataFrame(predictions)
    pred_frame.to_csv(run_dir/"predictions.csv",index=False)
    # No source article text in the reports. Error rows are joinable to private dataset by ID.
    pred_frame[(pred_frame.p_class1>=.5).astype(int)!=pred_frame.label].to_csv(run_dir/"errors.csv",index=False)
    (run_dir/"metrics.json").write_text(json.dumps(entry,indent=2)+"\n")
    return entry


def cross_overlap(corpus, external):
    """Flag exact and candidate near-overlap; never interpret as exhaustive."""
    train_text = [prepare_text(t) for t in corpus.text]
    ext_text = [prepare_text(t) for t in external.text]
    identities = {identity(t) for t in list(corpus.text)+train_text}
    exact = np.array([identity(t) in identities or identity(raw) in identities
                      for raw,t in zip(external.text,ext_text)])
    vec = HashingVectorizer(ngram_range=(3,3), n_features=2**20, binary=True,
                            alternate_sign=False, norm="l2")
    base = vec.transform(train_text)
    near = np.zeros(len(ext_text),dtype=bool)
    def grams(text):
        w = normalize(text).split()
        return set(zip(w,w[1:],w[2:])) or {tuple(w)}
    from functools import lru_cache
    @lru_cache(maxsize=256)
    def base_grams(i):
        return grams(train_text[i])
    comparisons = 0
    for start in range(0,len(ext_text),16):
        products = (vec.transform(ext_text[start:start+16]) @ base.T).tocsr()
        for r in range(products.shape[0]):
            i = start+r
            if exact[i]:
                continue
            a = grams(ext_text[i])
            for j,sim in zip(products.indices[products.indptr[r]:products.indptr[r+1]],
                             products.data[products.indptr[r]:products.indptr[r+1]]):
                if sim < .80:
                    continue
                comparisons += 1
                b = base_grams(int(j))
                if len(a & b)/len(a | b) >= .85:
                    near[i] = True
                    break
    return exact | near, {"exact_or_marker_normalized_removed":int(exact.sum()),
                          "near_candidates_verified":comparisons,"near_removed":int(near.sum()),
                          "note":"Hashed word-trigram candidates, exact Jaccard verification; not exhaustive and not a claim-in-article search."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/research"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--splits", choices=SPLITS,nargs="+",default=SPLITS)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--models",choices=MODELS+["lstm","custom_transformer","distilbert"],nargs="+",default=MODELS)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--paraphrases",type=Path,help="Reviewed label-preserving id,paraphrase,reviewer CSV")
    p.add_argument("--transformer-revision",help="Pinned 40-character Hugging Face DistilBERT commit SHA")
    args = p.parse_args()
    if args.epochs<1 or len(set(args.seeds))!=len(args.seeds) or len(set(args.splits))!=len(args.splits):
        p.error("Positive epochs and distinct seeds/splits required")
    if "distilbert" in args.models and not re.fullmatch(r"[a-f0-9]{40}",args.transformer_revision or ""):
        p.error("DistilBERT requires a pinned model revision")
    paraphrase_hash = digest(args.paraphrases) if args.paraphrases else None
    if args.paraphrases:
        args.paraphrases = pd.read_csv(args.paraphrases,dtype=str,keep_default_na=False)
        if not {"id","paraphrase","reviewer"} <= set(args.paraphrases) or args.paraphrases[["id","paraphrase","reviewer"]].apply(lambda s:s.str.strip().eq("")).any().any() or args.paraphrases.id.duplicated().any():
            p.error("Invalid or duplicate reviewed paraphrase records")
    manifest = json.loads((args.data/"manifest.json").read_text())
    df = load_prepared(args.data,manifest,"isot")
    externals, overlap = {}, {}
    for key in ("claims","articles"):
        if key not in manifest:
            continue
        external = load_prepared(args.data,manifest,key)
        matches, overlap[key] = cross_overlap(df,external)
        externals[key] = external[~matches]
    args.out.mkdir(parents=True,exist_ok=False)
    config = {"manifest":manifest,"seeds":args.seeds,"splits":args.splits,"models":args.models,"epochs":args.epochs,
              "transformer_revision":args.transformer_revision,"paraphrase_sha256":paraphrase_hash,"python":platform.python_version(),"sklearn":sklearn.__version__,
              "numpy":np.__version__,"git_commit":subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
              "overlap":overlap,"runs":[],"blocked":[]}
    def checkpoint():
        (args.out/"summary.json").write_text(json.dumps(config,indent=2)+"\n")
    checkpoint()
    for mode in args.splits:
        for seed in args.seeds:
            try:
                result = evaluate_protocol(df,externals,mode,seed,args,args.out/f"{mode}-{seed}")
                config["runs"].append(result)
            except Blocked as e:
                config["blocked"].append({"mode":mode,"seed":seed,"reason":str(e)})
            checkpoint()
    aggregates = []
    for mode in args.splits:
        for model in args.models:
            runs = [r["models"][model]["test"] for r in config["runs"] if r["mode"]==mode]
            if runs:
                aggregates.append({"mode":mode,"model":model,"runs":len(runs),
                                   **{f"{metric}_{stat}":float(fn([r[metric] for r in runs])) for metric in ("accuracy","macro_f1","ece_10_bins","brier") for stat,fn in (("mean",np.mean),("std",np.std))}})
    config["aggregates"] = aggregates
    config["status"] = "PARTIAL" if config["blocked"] or not externals or "articles" not in externals else "COMPLETED_WITH_LIMITATIONS"
    if not config["runs"]:
        config["status"] = "BLOCKED"
    checkpoint()
    print(f"{config['status']}: {len(config['runs'])} runs, {len(config['blocked'])} blocked; {args.out}")
    if not config["runs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
