#!/usr/bin/env python
# coding: utf-8

# In[6]:


from __future__ import annotations
import os
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional


# In[14]:


# location of dataset (change to your location)
data_folder = 

file_name = "synthetic_journeys.csv"
file_path = os.path.join(data_folder, file_name)

df = pd.read_csv(file_path, sep=',')

df['product'] = df['product'].astype('object')


# In[10]:


# set the additional states in the markov model (start and ends)
START, CONV, NULL = "START", "CONVERSION", "NULL"

# ---------------- Utilities ----------------

# ensure the timestamp column is in datetime format
# sort by user, then time, to ensure chronological order
# convert conversion flag to 0 or 1
def _ensure_types(df: pd.DataFrame,
                  user_col="user_id", time_col="timestamp",
                  channel_col="channel", converted_col="converted") -> pd.DataFrame:
    dfx = df.copy()
    if not np.issubdtype(dfx[time_col].dtype, np.datetime64):
        dfx[time_col] = pd.to_datetime(dfx[time_col], errors="coerce")
    dfx.sort_values([user_col, time_col], inplace=True)
    # coerce converted to {0,1}
    dfx[converted_col] = (dfx[converted_col].astype(float) > 0).astype(int)
    return dfx

#--------------------------------

# build journey paths per user as a list of states
# start with start, add each channel in order, end with conversion or null
def _build_paths(df: pd.DataFrame,
                 user_col="user_id", time_col="timestamp",
                 channel_col="channel", converted_col="converted") -> List[List[str]]:
    dfx = _ensure_types(df, user_col, time_col, channel_col, converted_col)
    paths = []
    for _, g in dfx.groupby(user_col, sort=False):
        seq = [START]
        seq.extend(g[channel_col].astype(str).tolist())
        seq.append(CONV if (g[converted_col] == 1).any() else NULL)
        paths.append(seq)
    return paths

#--------------------------------

# count how often a customer moves from a to b across all paths
def _transition_counts(paths: List[List[str]]) -> Dict[Tuple[str,str], int]:
    C = Counter()
    for p in paths:
        for a, b in zip(p[:-1], p[1:]):
            C[(a, b)] += 1
    return C

#--------------------------------

# build a transition probability matrix P from the raw counts
# states is the sorted list of all seen states
# for each transition (a,b) with count c, increment P[a,b] by c, track total outgoing from a
# normalize each row so that the probabilities sum to 1
def _transition_matrix(counts: Dict[Tuple[str,str], int]) -> Tuple[np.ndarray, List[str]]:
    states = sorted({s for ab in counts for s in ab})
    idx = {s:i for i,s in enumerate(states)}
    P = np.zeros((len(states), len(states)), dtype=float)
    out_counts = defaultdict(int)
    for (a,b), c in counts.items():
        ia, ib = idx[a], idx[b]
        P[ia, ib] += c
        out_counts[a] += c
    for s, i in idx.items():
        if out_counts[s] > 0:
            P[i, :] /= out_counts[s]
    return P, states

#--------------------------------

# split states into absorbing: once reach conversion or null, stop,
# and transient: everything else, including start
# extract canonical Markov pieces, Q = transitions among transients, R = transitions to absorbing
def _absorbing_components(P: np.ndarray, states: List[str]):
    absorbing = [i for i,s in enumerate(states) if s in {CONV, NULL}]
    transient = [i for i,s in enumerate(states) if s not in {CONV, NULL}]
    Q = P[np.ix_(transient, transient)]
    R = P[np.ix_(transient, absorbing)]
    return Q, R, transient, absorbing

#--------------------------------

# compute baseline probability of conversion from start using standard absorbing markov chain math
def _baseline_conv_prob(P: np.ndarray, states: List[str]) -> float:
    from numpy.linalg import inv, LinAlgError
    if P.size == 0:
        return 0.0
    Q, R, transient, absorbing = _absorbing_components(P, states)
    if Q.size == 0 or R.size == 0:
        return 0.0
    I = np.eye(Q.shape[0])
    try:
        N = inv(I - Q)
    except LinAlgError:
        eps = 1e-8
        N = np.linalg.pinv(I - Q + eps*np.eye(Q.shape[0]))
    B = N @ R
    absorbing_states = [states[i] for i in absorbing]
    if CONV not in absorbing_states:
        return 0.0
    conv_idx = absorbing_states.index(CONV)
    tnames = [states[i] for i in range(len(states)) if states[i] not in {CONV, NULL}]
    if START not in tnames:
        return 0.0
    start_idx = tnames.index(START)
    return float(B[start_idx, conv_idx])

#--------------------------------

# channel removal for removal effect
# delete any transition that starts from or goes to chosen channel
def _remove_channel(counts: Dict[Tuple[str,str], int], channel: str) -> Dict[Tuple[str,str], int]:
    # Simple “node deletion”: drop any edge that touches the channel.
    new_counts = Counter()
    for (a,b), c in counts.items():
        if a == channel or b == channel:
            continue
        new_counts[(a,b)] += c
    return new_counts

# ----------------- Public API -----------------
# markov attribution
# build paths, count transitions, make probability matrix. 
# compute baseline P(convert|START) = base
# use removal effect to calculate conversion drop when removing channels
def markov_attribution(df: pd.DataFrame,
                       user_col: str = "user_id",
                       time_col: str = "timestamp",
                       channel_col: str = "channel",
                       converted_col: str = "converted") -> pd.DataFrame:
    """
    Returns a table with removal_effect, attribution_weight, attribution_pct by channel.
    df must contain: user_id, timestamp, channel, converted(0/1)
    """
    paths = _build_paths(df, user_col, time_col, channel_col, converted_col)
    counts = _transition_counts(paths)
    P, states = _transition_matrix(counts)
    base = _baseline_conv_prob(P, states)

    # candidate channels = all states except the specials
    channels = [s for s in states if s not in {START, CONV, NULL}]
    deltas = {}
    for ch in channels:
        c2 = _remove_channel(counts, ch)
        if not c2:
            deltas[ch] = 0.0
            continue
        P2, S2 = _transition_matrix(c2)
        base2 = _baseline_conv_prob(P2, S2)
        deltas[ch] = max(base - base2, 0.0)

    total = sum(deltas.values()) or 1.0
    out = (pd.DataFrame({
            "channel": list(deltas.keys()),
            "removal_effect": list(deltas.values())
        })
        .assign(attribution_weight=lambda d: d["removal_effect"] / total,
                attribution_pct=lambda d: (d["removal_effect"] / total * 100).round(2))
        .sort_values("attribution_weight", ascending=False, ignore_index=True)
    )
    out.attrs["baseline_conv_prob"] = base
    return out




# create baseline model
# assign 100% of credit to final touch of each journey. 
def last_touch_attribution(df: pd.DataFrame,
                           user_col="user_id", time_col="timestamp",
                           channel_col="channel", converted_col="converted") -> pd.DataFrame:
    dfx = _ensure_types(df, user_col, time_col, channel_col, converted_col)
    dfx["conv_journey"] = dfx.groupby(user_col)[converted_col].transform("max")
    dconv = dfx[dfx["conv_journey"] == 1].sort_values([user_col, time_col]).copy()
    last = dconv.groupby(user_col).tail(1)

    if dconv.empty:
        return pd.DataFrame(columns=["channel","last_touch_share","last_touch_pct"])
    dconv["rank"] = dconv.groupby(user_col).cumcount()
    last = dconv.sort_values([user_col, "rank"]).groupby(user_col).tail(1)
    share = (last[channel_col].value_counts(normalize=True)
             .rename("last_touch_share").reset_index()
             .rename(columns={"index":"channel"}))
    share["last_touch_pct"] = (share["last_touch_share"] * 100).round(2)
    return share


# second baseline model
# count how many unique channels a customer touched (k). assign 1/k credit to that channel. 
# aggregate across users to find share
def linear_attribution(df: pd.DataFrame,
                       user_col="user_id", time_col="timestamp",
                       channel_col="channel", converted_col="converted") -> pd.DataFrame:
    dfx = _ensure_types(df, user_col, time_col, channel_col, converted_col)
    dfx["conv_journey"] = dfx.groupby(user_col)[converted_col].transform("max")
    dconv = dfx[dfx["conv_journey"] == 1]
    if dconv.empty:
        return pd.DataFrame(columns=["channel","linear_share","linear_pct"])
    credits = dconv.groupby([user_col, channel_col]).size().reset_index(name="touches")
    uniq = credits.groupby(user_col)[channel_col].nunique().rename("k").reset_index()
    credits = credits.merge(uniq, on=user_col)
    credits["credit"] = 1.0 / credits["k"]
    share = credits.groupby(channel_col)["credit"].sum()
    share = (share / share.sum()).rename("linear_share").reset_index()
    share["linear_pct"] = (share["linear_share"] * 100).round(2)
    return share


# In[11]:


# Core Markov attribution overall
attrib = markov_attribution(df)
print("Baseline P(convert) from START:", f"{attrib.attrs['baseline_conv_prob']:.4f}")
display(attrib)  # if in Jupyter

# Baselines
df = df.sort_values(["user_id", "timestamp"])
lt = last_touch_attribution(df)
lin = linear_attribution(df)
bench = (attrib[["channel","attribution_pct"]]
         .merge(lt, how="left")
         .merge(lin, how="left"))
display(bench.fillna(0))


# In[12]:


# find markov attribution for just shoes
df_jacket = df[(df["product"].isna()) | (df["product"] == "shoes")].copy()

# Core Markov attribution
attrib = markov_attribution(df_jacket)
print("Baseline P(convert) from START:", f"{attrib.attrs['baseline_conv_prob']:.4f}")
display(attrib)  # if in Jupyter

# Baselines
lt = last_touch_attribution(df_jacket)
lin = linear_attribution(df_jacket)
bench = (attrib[["channel","attribution_pct"]]
         .merge(lt, how="left")
         .merge(lin, how="left"))
display(bench.fillna(0))


# In[13]:


# find markov attribution for just jackets 
df_jacket = df[(df["product"].isna()) | (df["product"] == "jacket")].copy()

# Core Markov attribution
attrib = markov_attribution(df_jacket)
print("Baseline P(convert) from START:", f"{attrib.attrs['baseline_conv_prob']:.4f}")
display(attrib)  # if in Jupyter

# Baselines
lt = last_touch_attribution(df_jacket)
lin = linear_attribution(df_jacket)
bench = (attrib[["channel","attribution_pct"]]
         .merge(lt, how="left")
         .merge(lin, how="left"))
display(bench.fillna(0))

