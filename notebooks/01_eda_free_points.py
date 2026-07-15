#!/usr/bin/env python3
"""EDA "points gratuits" — Python pur (aucune dépendance), tourne immédiatement.

Répond aux vérifications à fort rendement du playbook §2 et teste les hypothèses H1/H2/H4/H6/H7 :
  1. Comptages & distribution des labels (sanity).
  2. Quasi-doublons de texte train<->test (H4 : points quasi-gratuits).
  3. Fuite d'ordre des IDs (H7 : label corrélé à l'ID ?).
  4. Overlap utilisateurs train/test dans la diffusion (force du pont transductif).
  5. Distribution des degrés / super-spreaders.
  6. FORCE DU SIGNAL COLLABORATIF (H1/H2) : leave-one-out sur le train, prédiction du label
     d'une news via la "fake-propensity" de ses partageurs. Donne un F1 estimé du signal social seul.
  7. Label propagation via projection news-news (H6) : kNN leave-one-out.

Usage : python notebooks/01_eda_free_points.py
"""
from __future__ import annotations
import os
import re
import math
from collections import defaultdict, Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
TRAIN_DIR = os.path.join(RAW, "news", "training")
TEST_DIR = os.path.join(RAW, "news", "test")
LABELS = os.path.join(RAW, "labels_training.txt")
NEWS_USER = os.path.join(RAW, "newsUser.txt")
USER_USER = os.path.join(RAW, "UserUser.txt")


def hr(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------- chargement
def load_labels():
    labels = {}
    with open(LABELS, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.lower().startswith("doc"):
                continue
            doc, cls = line.split(",")
            labels[int(doc)] = int(cls)
    return labels


def load_news_text(directory):
    texts = {}
    for fn in os.listdir(directory):
        if not fn.endswith(".txt"):
            continue
        nid = int(fn[:-4])
        with open(os.path.join(directory, fn), encoding="utf-8", errors="replace") as f:
            texts[nid] = f.read()
    return texts


def load_news_user():
    """news_id -> list of (user, count) ; user -> list of (news_id, count)."""
    news_sharers = defaultdict(list)
    user_news = defaultdict(list)
    with open(NEWS_USER, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            nid, uid, cnt = int(parts[0]), int(parts[1]), int(parts[2])
            news_sharers[nid].append((uid, cnt))
            user_news[uid].append((nid, cnt))
    return news_sharers, user_news


# ---------------------------------------------------------------- 1. counts
def analyse_counts(labels, train_txt, test_txt):
    hr("1. Comptages & labels")
    print(f"train news (txt) : {len(train_txt)} | test news (txt) : {len(test_txt)}")
    print(f"labels           : {len(labels)}")
    c = Counter(labels.values())
    print(f"distribution     : real(0)={c[0]}  fake(1)={c[1]}  -> prior fake = {c[1]/len(labels):.3f}")
    # ids présents dans labels mais pas dans train_txt et vice versa
    only_lab = set(labels) - set(train_txt)
    only_txt = set(train_txt) - set(labels)
    print(f"ids labels sans txt : {sorted(only_lab)[:10]}  (n={len(only_lab)})")
    print(f"ids txt train sans label : {sorted(only_txt)[:10]}  (n={len(only_txt)})")
    inter = set(train_txt) & set(test_txt)
    print(f"ids partagés train/test (txt) : {sorted(inter)[:10]}  (n={len(inter)})")


# ---------------------------------------------------------------- 2. dup
WORD_RE = re.compile(r"[a-z0-9]+")


def shingles(text, k=5):
    toks = WORD_RE.findall(text.lower())
    return set(tuple(toks[i:i + k]) for i in range(max(0, len(toks) - k + 1)))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def analyse_duplicates(train_txt, test_txt, labels):
    hr("2. Quasi-doublons train<->test (H4)  [shingles k=5, Jaccard]")
    tr_sh = {nid: shingles(t) for nid, t in train_txt.items()}
    te_sh = {nid: shingles(t) for nid, t in test_txt.items()}
    hits = []
    for te_id, tesh in te_sh.items():
        best, best_tr = 0.0, None
        for tr_id, trsh in tr_sh.items():
            j = jaccard(tesh, trsh)
            if j > best:
                best, best_tr = j, tr_id
        if best >= 0.30:
            hits.append((te_id, best_tr, best, labels.get(best_tr)))
    hits.sort(key=lambda x: -x[2])
    print(f"paires test~train avec Jaccard >= 0.30 : {len(hits)}")
    for te_id, tr_id, j, lab in hits[:25]:
        print(f"  test {te_id:>4}  ~  train {tr_id:>4}   J={j:.2f}   (label train={lab})")
    if not hits:
        print("  aucune -> pas de doublons évidents (mais tester d'autres seuils/methodes).")
    # doublons internes au train (utile pour la CV / redondance)
    dup_train = 0
    ids = list(tr_sh)
    for i in range(len(ids)):
        for jx in range(i + 1, len(ids)):
            if jaccard(tr_sh[ids[i]], tr_sh[ids[jx]]) >= 0.6:
                dup_train += 1
    print(f"paires train~train quasi-identiques (J>=0.6) : {dup_train}")


# ---------------------------------------------------------------- 3. id leak
def analyse_id_leak(labels):
    hr("3. Fuite d'ordre des IDs (H7)")
    items = sorted(labels.items())
    ids = [i for i, _ in items]
    labs = [l for _, l in items]
    # corrélation point-bisériale id<->label
    n = len(labs)
    mean_id = sum(ids) / n
    mean_l = sum(labs) / n
    cov = sum((ids[i] - mean_id) * (labs[i] - mean_l) for i in range(n)) / n
    sd_id = math.sqrt(sum((x - mean_id) ** 2 for x in ids) / n)
    sd_l = math.sqrt(sum((x - mean_l) ** 2 for x in labs) / n)
    corr = cov / (sd_id * sd_l) if sd_id and sd_l else 0.0
    print(f"corr(id, label) = {corr:+.3f}  (proche de 0 = pas de fuite d'ID)")
    # parité
    even = [l for i, l in items if i % 2 == 0]
    odd = [l for i, l in items if i % 2 == 1]
    print(f"fake rate id pair={sum(even)/len(even):.3f} (n={len(even)}) | "
          f"impair={sum(odd)/len(odd):.3f} (n={len(odd)})")
    # runs : nombre de changements de label le long des ids triés
    changes = sum(1 for i in range(1, n) if labs[i] != labs[i - 1])
    exp_changes = 2 * n * mean_l * (1 - mean_l)  # attendu si aléatoire
    print(f"changements de label le long des IDs triés : {changes} "
          f"(attendu si aléatoire ~ {exp_changes:.0f}) -> "
          f"{'blocs contigus suspects' if changes < 0.6 * exp_changes else 'pas de structure de bloc évidente'}")


# ---------------------------------------------------------------- 4. overlap
def analyse_overlap(labels, test_txt, news_sharers, user_news):
    hr("4. Overlap utilisateurs train/test (pont transductif)")
    train_ids = set(labels)
    test_ids = set(test_txt)
    users_train = set()
    users_test = set()
    for nid, sh in news_sharers.items():
        us = {u for u, _ in sh}
        if nid in train_ids:
            users_train |= us
        if nid in test_ids:
            users_test |= us
    inter = users_train & users_test
    print(f"users partageant >=1 news train : {len(users_train)}")
    print(f"users partageant >=1 news test  : {len(users_test)}")
    print(f"users pont (train ET test)      : {len(inter)}  "
          f"({len(inter)/max(1,len(users_test))*100:.1f}% des users test)")
    # combien de news test ont au moins un user-pont
    covered = 0
    for nid in test_ids:
        us = {u for u, _ in news_sharers.get(nid, [])}
        if us & users_train:
            covered += 1
    print(f"news test reliées au train via >=1 user commun : {covered}/{len(test_ids)}")


# ---------------------------------------------------------------- 5. degrees
def analyse_degrees(news_sharers, user_news):
    hr("5. Degrés / super-spreaders")
    shares_per_news = {n: sum(c for _, c in sh) for n, sh in news_sharers.items()}
    users_per_news = {n: len(sh) for n, sh in news_sharers.items()}
    news_per_user = {u: len(ns) for u, ns in user_news.items()}
    def stats(d, name):
        vals = sorted(d.values())
        n = len(vals)
        print(f"  {name:<22} n={n:>6}  min={vals[0]}  med={vals[n//2]}  "
              f"max={vals[-1]}  mean={sum(vals)/n:.1f}")
    stats(shares_per_news, "shares / news")
    stats(users_per_news, "unique users / news")
    stats(news_per_user, "news / user")
    top = sorted(news_per_user.items(), key=lambda x: -x[1])[:10]
    print(f"  top super-spreaders (news partagées) : {[c for _, c in top]}")
    solo = sum(1 for v in news_per_user.values() if v == 1)
    print(f"  users n'ayant partagé qu'1 news : {solo} "
          f"({solo/len(news_per_user)*100:.1f}%) -> peu informatifs collaborativement")


# ---------------------------------------------------------------- 6. collab signal
def analyse_collaborative(labels, news_sharers, user_news):
    hr("6. FORCE DU SIGNAL COLLABORATIF — leave-one-out (H1/H2)")
    train_ids = set(labels)
    prior = sum(labels.values()) / len(labels)

    # pour chaque user : news train partagées + label
    def user_train_news(u):
        return [(nid, labels[nid]) for nid, _ in user_news.get(u, []) if nid in train_ids]

    preds = {}
    n_informative = 0
    for target in train_ids:
        num = 0.0
        den = 0.0
        for u, cnt in news_sharers.get(target, []):
            others = [(nid, lab) for nid, lab in user_train_news(u) if nid != target]
            if not others:
                continue
            prop = sum(lab for _, lab in others) / len(others)  # fake-propensity leave-one-out
            w = math.log1p(cnt) + 1.0
            num += w * prop
            den += w
        if den > 0:
            preds[target] = num / den
            n_informative += 1
        else:
            preds[target] = prior  # aucun sharer informatif -> prior

    # métriques
    def f1_at(th):
        tp = fp = fn = 0
        for nid, lab in labels.items():
            pred = 1 if preds[nid] >= th else 0
            if pred == 1 and lab == 1:
                tp += 1
            elif pred == 1 and lab == 0:
                fp += 1
            elif pred == 0 and lab == 1:
                fn += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    acc = sum(1 for nid, lab in labels.items()
              if (preds[nid] >= 0.5) == bool(lab)) / len(labels)
    # AUC (Mann-Whitney)
    pos = [preds[n] for n, l in labels.items() if l == 1]
    neg = [preds[n] for n, l in labels.items() if l == 0]
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    auc = wins / (len(pos) * len(neg))
    best_th, best_f1 = max(((th / 100, f1_at(th / 100)) for th in range(1, 100)),
                           key=lambda x: x[1])
    print(f"news train avec >=1 sharer informatif : {n_informative}/{len(train_ids)}")
    print(f"F1 @0.5 = {f1_at(0.5):.3f} | accuracy @0.5 = {acc:.3f} | AUC = {auc:.3f}")
    print(f"F1 optimal = {best_f1:.3f} @ seuil {best_th:.2f}")
    print("  -> si F1 élevé, le signal SOCIAL SEUL est déjà très fort (valide H1/H2).")


# ---------------------------------------------------------------- 7. news-news knn
def analyse_news_news_knn(labels, news_sharers):
    hr("7. Projection news-news + kNN leave-one-out (H6, label propagation)")
    train_ids = set(labels)
    # ensemble d'users par news (train)
    news_users = {n: {u for u, _ in news_sharers.get(n, [])} for n in train_ids}
    ids = list(train_ids)
    prior = sum(labels.values()) / len(labels)
    preds = {}
    for target in ids:
        ut = news_users[target]
        if not ut:
            preds[target] = prior
            continue
        num = den = 0.0
        for other in ids:
            if other == target:
                continue
            uo = news_users[other]
            if not uo:
                continue
            inter = len(ut & uo)
            if inter == 0:
                continue
            sim = inter / (len(ut) + len(uo) - inter)  # Jaccard sur users communs
            num += sim * labels[other]
            den += sim
        preds[target] = (num / den) if den > 0 else prior

    def f1_at(th):
        tp = fp = fn = 0
        for nid, lab in labels.items():
            pred = 1 if preds[nid] >= th else 0
            tp += pred == 1 and lab == 1
            fp += pred == 1 and lab == 0
            fn += pred == 0 and lab == 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    connected = sum(1 for n in ids if any(
        (news_users[n] & news_users[o]) for o in ids if o != n))
    acc = sum(1 for nid, lab in labels.items()
              if (preds[nid] >= 0.5) == bool(lab)) / len(labels)
    best_th, best_f1 = max(((th / 100, f1_at(th / 100)) for th in range(1, 100)),
                           key=lambda x: x[1])
    print(f"news train reliées à >=1 autre news (users communs) : {connected}/{len(ids)}")
    print(f"F1 @0.5 = {f1_at(0.5):.3f} | accuracy @0.5 = {acc:.3f}")
    print(f"F1 optimal = {best_f1:.3f} @ seuil {best_th:.2f}")
    print("  -> proxy de la force d'une label propagation transductive.")


def main():
    labels = load_labels()
    train_txt = load_news_text(TRAIN_DIR)
    test_txt = load_news_text(TEST_DIR)
    news_sharers, user_news = load_news_user()

    analyse_counts(labels, train_txt, test_txt)
    analyse_duplicates(train_txt, test_txt, labels)
    analyse_id_leak(labels)
    analyse_overlap(labels, test_txt, news_sharers, user_news)
    analyse_degrees(news_sharers, user_news)
    analyse_collaborative(labels, news_sharers, user_news)
    analyse_news_news_knn(labels, news_sharers)
    print("\n(fin EDA)")


if __name__ == "__main__":
    main()
