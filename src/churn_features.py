"""Shared feature code for the churn project.

Everything a model needs at a cut-off date, built only from data strictly before that date:
- make_labels: who is at risk at the cut-off, and who cancels in the following 10 days (notebook 05);
- model3_features: the 40 features of Model 3 (notebooks 05 and 10, unchanged);
- new_features: the 17 behavioural features of notebook 16;
- listening_features: listening time and music-diversity features (notebook 17).

Usage from a notebook in notebooks/:
    import sys; sys.path.append("..")
    from src.churn_features import *
"""
import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
HORIZON = 10 * DAY
WINDOW_START = pd.Timestamp("2018-10-01")
CANCEL_PAGES = ["Cancel", "Cancellation Confirmation"]
PAGES = ["NextSong", "Thumbs Down", "Thumbs Up", "Roll Advert", "Downgrade", "Upgrade",
         "Add Friend", "Add to Playlist", "Help", "Error"]
DEVICES = {"Macintosh": "os_mac", "Linux": "os_linux", "iPhone": "os_iphone", "iPad": "os_ipad"}
EXTRA_PAGES = ["Home", "Settings", "Save Settings", "Logout", "About"]
COLS = ["userId", "page", "sessionId", "level", "gender", "registration", "auth", "userAgent", "time",
        "itemInSession", "length", "artist", "song"]


def load_raw(path):
    """All rows of a raw file, with the columns the features use."""
    return pd.read_parquet(path, columns=COLS)


def clean(raw, cutoff):
    """Logged-in rows strictly before the cut-off, without the cancellation pages, sorted by time (notebook 10)."""
    df = raw[(raw["auth"] == "Logged In") & (raw["time"] < cutoff) & ~raw["page"].isin(CANCEL_PAGES)]
    return df.sort_values("time", kind="stable")


# ---------------------------------------------------------------- labels (notebook 05)
def make_labels(raw, cutoff, horizon=HORIZON):
    """At risk = logged-in activity before the cut-off and not cancelled before it.
    Label 1 = cancels in [cut-off, cut-off + horizon)."""
    cancel_time = raw.loc[raw["page"] == "Cancellation Confirmation"].groupby("userId")["time"].min()
    before = raw[(raw["time"] < cutoff) & (raw["auth"] == "Logged In")]
    at_risk = pd.Index(before["userId"].unique()).difference(cancel_time[cancel_time < cutoff].index)
    t = cancel_time.reindex(at_risk)
    label = ((t >= cutoff) & (t < cutoff + horizon)).astype(int).rename("churn")
    label.index.name = "userId"
    return label


# ---------------------------------------------------------------- Model 3 features (notebooks 05 and 10)
def _base17(df):
    """notebook 05, build_features: 17 features over the whole history before the cut-off."""
    pages = pd.crosstab(df["userId"], df["page"]).reindex(columns=PAGES, fill_value=0)
    n_sessions = df.groupby("userId")["sessionId"].nunique()
    songs = pages["NextSong"].clip(lower=1)
    g = df.groupby("userId")
    feats = pd.DataFrame({
        "songs_per_session": pages["NextSong"] / n_sessions,
        "thumbs_down_per_song": pages["Thumbs Down"] / songs,
        "ads_per_song": pages["Roll Advert"] / songs,
        "downgrade_per_session": pages["Downgrade"] / n_sessions,
        "days_registered_at_start": (WINDOW_START - g["registration"].first()).dt.days,
        "paid_share": (df["level"] == "paid").groupby(df["userId"]).mean(),
        "is_female": (g["gender"].first() == "F").astype(int),
        "thumbs_up_per_song": pages["Thumbs Up"] / songs,
        "friends_per_session": pages["Add Friend"] / n_sessions,
        "playlist_adds_per_song": pages["Add to Playlist"] / songs,
        "help_per_session": pages["Help"] / n_sessions,
        "errors_per_session": pages["Error"] / n_sessions,
        "upgrade_per_session": pages["Upgrade"] / n_sessions,
    })
    agent = g["userAgent"].first().astype(str)
    for name, col in DEVICES.items():
        feats[col] = agent.str.contains(name, regex=False).astype(int)
    return feats


def _behaviour(df, users):
    """notebook 10, behaviour: the 11 behavioural rates (0 for a user with no rows)."""
    pages = pd.crosstab(df["userId"], df["page"]).reindex(columns=PAGES, fill_value=0)
    sessions = df.groupby("userId")["sessionId"].nunique()
    songs = pages["NextSong"].clip(lower=1)
    f = pd.DataFrame({
        "songs_per_session": pages["NextSong"] / sessions,
        "thumbs_down_per_song": pages["Thumbs Down"] / songs,
        "ads_per_song": pages["Roll Advert"] / songs,
        "downgrade_per_session": pages["Downgrade"] / sessions,
        "paid_share": (df["level"] == "paid").groupby(df["userId"]).mean(),
        "thumbs_up_per_song": pages["Thumbs Up"] / songs,
        "friends_per_session": pages["Add Friend"] / sessions,
        "playlist_adds_per_song": pages["Add to Playlist"] / songs,
        "help_per_session": pages["Help"] / sessions,
        "errors_per_session": pages["Error"] / sessions,
        "upgrade_per_session": pages["Upgrade"] / sessions,
    })
    return f.reindex(users).fillna(0)


def _recency(df, cutoff, users):
    """notebook 10, recency: 12 recency and trend features at the cut-off."""
    days = lambda td: td.dt.total_seconds() / 86400
    count = lambda d, mask: mask.groupby(d["userId"]).sum().reindex(users).fillna(0)
    g = df.groupby("userId")
    first, last = g["time"].min().reindex(users), g["time"].max().reindex(users)
    observed = days(cutoff - first)
    recent, before = df[df["time"] >= cutoff - 7 * DAY], df[df["time"] < cutoff - 7 * DAY]
    days_before = (observed - 7).clip(lower=1)
    songs7, songs_b = count(recent, recent["page"] == "NextSong"), count(before, before["page"] == "NextSong")
    sess7 = recent.groupby("userId")["sessionId"].nunique().reindex(users).fillna(0)
    sess_b = before.groupby("userId")["sessionId"].nunique().reindex(users).fillna(0)
    td7, td_b = count(recent, recent["page"] == "Thumbs Down"), count(before, before["page"] == "Thumbs Down")
    last_dg = df[df["page"] == "Downgrade"].groupby("userId")["time"].max().reindex(users)
    recent14 = df[df["time"] >= cutoff - 14 * DAY]
    return pd.DataFrame({
        "days_since_last_activity": days(cutoff - last),
        "days_since_last_downgrade_visit": days(cutoff - last_dg).fillna(observed),
        "tenure_at_cutoff": days(cutoff - g["registration"].first().reindex(users)),
        "songs_last_7d": songs7,
        "sessions_last_7d": sess7,
        "active_days_last_7d": recent.groupby("userId")["time"].apply(lambda t: t.dt.normalize().nunique()).reindex(users).fillna(0),
        "songs_trend": (songs7 / 7 + 1) / (songs_b / days_before + 1),
        "sessions_trend": (sess7 / 7 + 1) / (sess_b / days_before + 1),
        "thumbs_down_trend": td7 / songs7.clip(lower=1) - td_b / songs_b.clip(lower=1),
        "is_paid_at_cutoff": (g["level"].last().reindex(users) == "paid").astype(int),
        "downgraded_last_14d": (count(recent14, recent14["page"] == "Submit Downgrade") > 0).astype(int),
        "upgraded_last_14d": (count(recent14, recent14["page"] == "Submit Upgrade") > 0).astype(int),
    }, index=users)


def model3_features(df, cutoff, users):
    """The 40 features of Model 3: whole-history features, the same rates over the last 7 days, and recency/trend.
    df must come from clean(raw, cutoff)."""
    base = _base17(df).reindex(users)
    recent = _behaviour(df[df["time"] >= cutoff - 7 * DAY], users).add_suffix("_7d")
    return base.join(recent).join(_recency(df, cutoff, users))


# ---------------------------------------------------------------- notebook 16 features
def new_features(df, cutoff, users):
    """Session length, unused pages, ads while on the free plan, plan switches (notebook 16)."""
    df = df[df["userId"].isin(users)]
    out = {}
    for suffix, d in [("", df), ("_7d", df[df["time"] >= cutoff - 7 * DAY])]:
        sessions = d.groupby(["userId", "sessionId"])["time"].agg(["min", "max"])
        minutes = (sessions["max"] - sessions["min"]).dt.total_seconds() / 60
        out[f"session_minutes{suffix}"] = minutes.groupby("userId").mean()
        n_sessions = sessions.groupby("userId").size()
        pages = pd.crosstab(d["userId"], d["page"]).reindex(columns=EXTRA_PAGES + ["NextSong"], fill_value=0)
        for p in EXTRA_PAGES:
            out[f"{p.lower().replace(' ', '_')}_per_session{suffix}"] = pages[p] / n_sessions
        active_days = d.groupby("userId")["time"].apply(lambda t: t.dt.normalize().nunique())
        out[f"songs_per_active_day{suffix}"] = pages["NextSong"] / active_days
        free = d[d["level"] == "free"]
        fp = pd.crosstab(free["userId"], free["page"]).reindex(columns=["NextSong", "Roll Advert"], fill_value=0)
        out[f"ads_per_free_song{suffix}"] = fp["Roll Advert"] / fp["NextSong"].clip(lower=1)
    out["switched_plan"] = (df.groupby("userId")["level"].nunique() > 1).astype(int)
    return pd.DataFrame(out).reindex(users).fillna(0)


# ---------------------------------------------------------------- notebook 17 features
def listening_features(df, cutoff, users):
    """Listening time and music diversity, over the whole history and the last 7 days."""
    songs = df[(df["page"] == "NextSong") & df["userId"].isin(users)]
    songs = songs.assign(day=songs["time"].dt.normalize())
    out = {}
    for suffix, d in [("", songs), ("_7d", songs[songs["time"] >= cutoff - 7 * DAY])]:
        g = d.groupby("userId")
        n = g.size()
        out[f"listen_minutes_per_active_day{suffix}"] = g["length"].sum() / 60 / g["day"].nunique()
        out[f"unique_artists_per_song{suffix}"] = g["artist"].nunique() / n
        out[f"repeat_song_share{suffix}"] = 1 - g["song"].nunique() / n
    g = songs.groupby("userId")
    out["avg_song_minutes"] = g["length"].mean() / 60
    out["top_artist_share"] = songs.groupby(["userId", "artist"]).size().groupby("userId").max() / g.size()
    return pd.DataFrame(out).reindex(users).fillna(0)


def all_features(raw, cutoff, users):
    """Every feature at a cut-off, for the given users."""
    df = clean(raw, cutoff)
    return (model3_features(df, cutoff, users)
            .join(new_features(df, cutoff, users))
            .join(listening_features(df, cutoff, users)))
