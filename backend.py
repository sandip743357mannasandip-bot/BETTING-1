"""
backend.py -- app helpers from v1 + the v2 prediction model
(Dixon-Coles style ratings + Poisson GLM + Random Forest -> Poisson scorelines)
"""
import os, math, glob, warnings
import numpy as np
import pandas as pd
import unicodedata
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SEASON_DATES = {
    "2024-2025": ("2024-07-01","2025-06-30"),
    "2023-2024": ("2023-07-01","2024-06-30"),
    "2022-2023": ("2022-07-01","2023-06-30"),
    "2021-2022": ("2021-07-01","2022-06-30"),
    "2020-2021": ("2020-07-01","2021-06-30"),
    "2019-2020": ("2019-07-01","2020-06-30"),
    "2018-2019": ("2018-07-01","2019-06-30"),
    "2017-2018": ("2017-07-01","2018-06-30"),
    "2016-2017": ("2016-07-01","2017-06-30"),
    "2015-2016": ("2015-07-01","2016-06-30"),
    "2014-2015": ("2014-07-01","2015-06-30"),
    "2013-2014": ("2013-07-01","2014-06-30"),
    "2012-2013": ("2012-07-01","2013-06-30"),
    "2011-2012": ("2011-07-01","2012-06-30"),
    "2010-2011": ("2010-07-01","2011-06-30"),
    "2009-2010": ("2009-07-01","2010-06-30"),
    "2008-2009": ("2008-07-01","2009-06-30"),
}


LALIGA_TEAMS = {
    "2025-2026": [
        "Alaves","Athletic Club","Atlético Madrid","Barcelona","Celta Vigo",
        "Elche","Espanyol","Getafe","Girona","Levante",
        "Mallorca","Osasuna","Oviedo","Rayo Vallecano","Real Betis",
        "Real Madrid","Real Sociedad","Sevilla","Valencia","Villarreal"
    ],
    "2024-2025": [
        "Barcelona","Real Madrid","Atlético Madrid","Athletic Club","Villarreal",
        "Real Betis","Celta Vigo","Rayo Vallecano","Osasuna","Mallorca",
        "Real Sociedad","Valencia","Getafe","Espanyol","Deportivo Alaves",
        "Girona","Sevilla","Leganes","Las Palmas","Valladolid"
    ],
    "2023-2024": [
        "Real Madrid","Barcelona","Girona","Atlético Madrid","Athletic Club",
        "Real Sociedad","Real Betis","Villarreal","Valencia","Deportivo Alaves",
        "Osasuna","Las Palmas","Getafe","Celta Vigo","Sevilla",
        "Cadiz","Mallorca","Granada","Almeria","Rayo Vallecano"
    ],
    "2022-2023": [
        "Barcelona","Real Madrid","Atlético Madrid","Real Sociedad","Villarreal",
        "Real Betis","Osasuna","Athletic Club","Rayo Vallecano","Mallorca",
        "Girona","Cadiz","Almeria","Getafe","Espanyol",
        "Celta Vigo","Sevilla","Valencia","Valladolid","Elche"
    ],
    "2021-2022": [
        "Real Madrid","Barcelona","Atlético Madrid","Sevilla","Real Betis",
        "Real Sociedad","Villarreal","Athletic Club","Valencia","Osasuna",
        "Celta Vigo","Rayo Vallecano","Elche","Getafe","Espanyol",
        "Deportivo Alaves","Levante","Mallorca","Granada","Cadiz"
    ],
    "2020-2021": [
        "Atlético Madrid","Real Madrid","Barcelona","Sevilla","Real Sociedad",
        "Real Betis","Villarreal","Celta Vigo","Athletic Club","Cadiz",
        "Levante","Valencia","Osasuna","Granada","Deportivo Alaves",
        "Elche","Getafe","Huesca","Valladolid","Eibar"
    ],
    "2019-2020": [
        "Real Madrid","Barcelona","Atlético Madrid","Sevilla","Villarreal",
        "Real Sociedad","Granada","Getafe","Valencia","Osasuna",
        "Athletic Club","Levante","Valladolid","Eibar","Real Betis",
        "Deportivo Alaves","Celta Vigo","Leganes","Mallorca","Espanyol"
    ],
    "2018-2019": [
        "Barcelona","Atlético Madrid","Real Madrid","Valencia","Getafe",
        "Sevilla","Espanyol","Athletic Club","Real Sociedad","Real Betis",
        "Deportivo Alaves","Eibar","Leganes","Villarreal","Levante",
        "Valladolid","Celta Vigo","Girona","Huesca","Rayo Vallecano"
    ],
}

FORMATIONS = {
    "4-3-3":   ["GK","RB","CB","CB","LB","CM","CM","CM","RW","ST","LW"],
    "4-4-2":   ["GK","RB","CB","CB","LB","RM","CM","CM","LM","ST","ST"],
    "4-2-3-1": ["GK","RB","CB","CB","LB","DM","DM","AM","RW","LW","ST"],
    "4-5-1":   ["GK","RB","CB","CB","LB","RM","CM","CM","CM","LM","ST"],
    "4-1-4-1": ["GK","RB","CB","CB","LB","DM","RM","CM","CM","LM","ST"],
    "3-5-2":   ["GK","CB","CB","CB","RM","CM","CM","CM","LM","ST","ST"],
    "3-4-3":   ["GK","CB","CB","CB","RM","CM","CM","LM","RW","ST","LW"],
    "3-5-1-1": ["GK","CB","CB","CB","RM","CM","CM","CM","LM","AM","ST"],
    "5-3-2":   ["GK","RB","CB","CB","CB","LB","CM","CM","CM","ST","ST"],
    "5-4-1":   ["GK","RB","CB","CB","CB","LB","RM","CM","CM","LM","ST"],
    "4-4-1-1": ["GK","RB","CB","CB","LB","RM","CM","CM","LM","AM","ST"],
    "4-2-2-2":  ["GK","RB","CB","CB","LB","CM","CM","AM","AM","ST","ST"],
    "3-4-1-2":  ["GK","CB","CB","CB","RM","CM","CM","LM","AM","ST","ST"],
    "4-3-1-2":  ["GK","RB","CB","CB","LB","CM","CM","CM","AM","ST","ST"],
}

SLOT_TO_GROUP = {
    "GK":"GK","CB":"DEF","LB":"DEF","RB":"DEF",
    "DM":"MID","CM":"MID","LM":"MID","RM":"MID","AM":"MID",
    "ST":"FWD","LW":"FWD","RW":"FWD",
}


COL_ALIASES = {
    # Goals
    "Goals": ["Goals","G","Gls","Goal","goals"],
    # Assists
    "Assists": ["Assists","Ast","A","assists"],
    # Shots
    "Shots": ["Shots","Sh","shots","Shot"],
    # Shots on Target
    "SoT": ["SoT","shots_on_target","Shots on Target","ShotsOnTarget","sot"],
    # Minutes
    "Minutes": ["Minutes","Min","Mins","minutes","min"],
    # Team Goals
    "TeamGoals": ["TeamGoals","GF","team_goals","Goals For","GoalsFor"],
    # Opp Goals
    "OppGoals": ["OppGoals","GA","opp_goals","Goals Against","GoalsAgainst"],
    # Venue
    "Venue": ["Venue","venue","Home/Away","HomeAway","location"],
    # Opponent
    "Opponent": ["Opponent","opponent","Opp","opp","vs","Against"],
    # Result
    "Result": ["Result","result","Res","res","W/D/L"],
    # Tackles
    "TacklesWon": ["TacklesWon","Tkl","tackles_won","Tackles"],
    # Interceptions
    "Interceptions": ["Interceptions","Int","interceptions"],
    # Date
    "Date": ["Date","date","Match Date","MatchDate"],
    # Team
    "Team": ["Team","team","Club","club","Squad"],
    # Season
    "Season": ["Season","season","Szn"],
}

def find_player_data_dir():
    for name in ["PLAYER DATA","player_data","Player Data","PLAYER_DATA","data","DATA"]:
        p = os.path.join(BASE_DIR, name)
        if os.path.isdir(p) and glob.glob(os.path.join(p,"*.csv")):
            return p
    for item in os.listdir(BASE_DIR):
        full = os.path.join(BASE_DIR, item)
        if os.path.isdir(full) and glob.glob(os.path.join(full,"*.csv")):
            return full
    return BASE_DIR

PLAYER_DATA_DIR = find_player_data_dir()

def get_season_range(season):
    if season in SEASON_DATES:
        s, e = SEASON_DATES[season]
        return pd.Timestamp(s), pd.Timestamp(e)
    try:
        yr = int(str(season).split("-")[0])
        return pd.Timestamp(f"{yr}-07-01"), pd.Timestamp(f"{yr+1}-06-30")
    except:
        return pd.Timestamp("2024-07-01"), pd.Timestamp("2025-06-30")

def season_mask(df, season):
    s, e = get_season_range(season)
    return (df["Date"] >= s) & (df["Date"] <= e)

def clean_player_name(filepath):
    name = os.path.splitext(os.path.basename(filepath))[0]
    if " - " in name:
        name = name.split(" - ")[0]
    return name.strip()

def normalize(name):
    import unicodedata
    # Extra replacements for characters NFKD does not decompose
    extra = {
        "ø":"o","Ø":"O","ð":"d","Ð":"D","þ":"th","æ":"ae",
        "Æ":"AE","ł":"l","Ł":"L","ß":"ss","đ":"d","ħ":"h",
        "ĸ":"k","ŋ":"n","ŧ":"t","ı":"i",
    }
    name = str(name)
    for char, repl in extra.items():
        name = name.replace(char, repl)
    name = unicodedata.normalize("NFKD", name)
    return "".join(c for c in name if not unicodedata.combining(c)).lower().strip()

def safe_col(df, col):
    return float(df[col].sum()) if col in df.columns else 0.0

def safe_mean(df, col, default=0.0):
    return float(df[col].mean()) if col in df.columns and len(df) > 0 else default


def standardise_columns(df):
    """Rename any column variants to standard names."""
    rename_map = {}
    existing = set(df.columns.str.strip())

    for std_name, variants in COL_ALIASES.items():
        if std_name in existing:
            continue  # already correct
        for variant in variants:
            if variant in existing:
                rename_map[variant] = std_name
                break

    if rename_map:
        df = df.rename(columns=rename_map)

    
    df.columns = df.columns.str.strip()

   
    defaults = {
        "Goals": 0, "Assists": 0, "Shots": 0, "SoT": 0,
        "Minutes": 90, "TacklesWon": 0, "Interceptions": 0,
        "TeamGoals": 0, "OppGoals": 0,
        "Venue": "Home", "Opponent": "Unknown", "Result": "D"
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    
    for col in ["Goals","Assists","Shots","SoT","Minutes","TacklesWon",
                "Interceptions","TeamGoals","OppGoals","Yellow","Red"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

   
    if "Opponent" in df.columns:
        replacements = {"Ã©":"é","Ã¡":"á","Ã­":"í","Ã³":"ó","Ãº":"ú","Ã±":"ñ","Ã":"Á"}
        for bad, good in replacements.items():
            df["Opponent"] = df["Opponent"].str.replace(bad, good, regex=False)

    
    df["G/Sh"]  = df.apply(lambda r: r["Goals"]/r["Shots"] if r["Shots"] > 0 else 0, axis=1)
    df["G/SoT"] = df.apply(lambda r: r["Goals"]/r["SoT"]   if r["SoT"]   > 0 else 0, axis=1)

    return df


def load_all_players():
    players = {}
    for path in glob.glob(os.path.join(PLAYER_DATA_DIR, "*.csv")):
        if "SEASON_DATA" in os.path.basename(path).upper():
            continue
        name = clean_player_name(path)
        try:
            df = pd.read_csv(path, encoding="latin1")
            df.columns = df.columns.str.strip()

            #
            date_col = next((c for c in df.columns
                           for v in COL_ALIASES["Date"] if c == v), None)
            if date_col and date_col != "Date":
                df = df.rename(columns={date_col: "Date"})
            if "Date" not in df.columns:
                continue
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).copy()

            
            df = standardise_columns(df)
            players[name] = df

        except Exception as e:
            print(f"Skipping {os.path.basename(path)}: {e}")
    return players


def load_season_data():
    search_paths = [os.path.join(PLAYER_DATA_DIR, "SEASON_DATA.csv"),
                    os.path.join(BASE_DIR, "SEASON_DATA.csv")]
    try:
        for item in os.listdir(BASE_DIR):
            full = os.path.join(BASE_DIR, item)
            if os.path.isdir(full):
                search_paths.append(os.path.join(full, "SEASON_DATA.csv"))
    except:
        pass

    path = next((p for p in search_paths if os.path.exists(p)), None)
    if path is None:
        return {}

    df = pd.read_csv(path)
    df.columns = [c.strip().upper() for c in df.columns]
    result = {}
    for _, row in df.iterrows():
        season = str(row["SEASON"]).strip()
        club   = str(row["TEAM"]).strip()
        player = str(row["PLAYER"]).strip()
        if player.startswith("_placeholder_"):
            result.setdefault(season, {}).setdefault(club, [])
            continue
        result.setdefault(season, {}).setdefault(club, []).append(player)
    return result

def get_all_seasons(season_data):
    # Only La Liga seasons the model can predict (it has no training data before 2018-19)
    return sorted(LALIGA_TEAMS, reverse=True)

def get_clubs_for_season(season_data, season):
    return sorted(LALIGA_TEAMS.get(season, []))

def club_key(club):
    """Same key for every spelling of a club: 'Alavés', 'Deportivo Alaves', 'Alaves'."""
    return canon_team(club).lower()

def get_squad_for_season(season_data, players_dict, club, season):
    wanted = club_key(club)
    season_players = [p for name, squad in season_data.get(season, {}).items()
                      if club_key(name) == wanted for p in squad]
    csv_norm = {normalize(n): n for n in players_dict.keys()}
    return sorted({csv_norm[normalize(p)] for p in season_players if normalize(p) in csv_norm})

SLOT_POSITIONS = {
    "GK": ["GK"],
    "CB": ["CB", "DEF", "DF"], "RB": ["RB", "DEF", "DF"], "LB": ["LB", "DEF", "DF"],
    "DM": ["DM", "CM", "MF"], "CM": ["CM", "DM", "AM", "MF"], "AM": ["AM", "CM", "MF"],
    "RM": ["RM", "RW", "CM"], "LM": ["LM", "LW", "CM"],
    "RW": ["RW", "RM", "FW"], "LW": ["LW", "LM", "FW"], "ST": ["FW", "ST"],
}

def rank_for_slot(players_dict, names, slot, match_date):
    """Best choice first: right position, then most minutes in the year before the match."""
    return sorted(names, key=lambda n: _slot_key(players_dict, n, slot, match_date))

def default_xi(players_dict, squad, slots, match_date):
    """Default line-up: fill every exact position first, then the nearest positions."""
    xi = [None] * len(slots)
    keys = {(i, n): _slot_key(players_dict, n, s, match_date)
            for i, s in enumerate(slots) for n in squad}
    for (i, n) in sorted(keys, key=keys.get):
        if xi[i] is None and n not in xi:
            xi[i] = n
    return xi

def _slot_key(players_dict, name, slot, match_date):
    date = pd.Timestamp(match_date)
    wanted = SLOT_POSITIONS.get(slot, [slot])

    df = players_dict[name]
    past = df[df["Date"] < date]
    recent = past[past["Date"] >= date - pd.Timedelta(days=365)]
    pos = past["Position"].dropna().tail(30) if "Position" in past.columns else pd.Series(dtype=str)
    pos = pos[pos.isin([p for v in SLOT_POSITIONS.values() for p in v])]
    main = pos.mode().iloc[0] if len(pos) else None
    fit = wanted.index(main) if main in wanted else len(wanted)
    if slot != "GK" and main == "GK":
        fit = 99                      # never default a keeper into an outfield slot
    return (fit, -recent["Minutes"].sum(), name)


# ----------------------------------------------------------------------------------------------
# 1. LOADING / CLEANING
# ----------------------------------------------------------------------------------------------
TEAM_FIX = {
    "Dep La Coruna": "Deportivo La Coruna", "Dep. La Coruna": "Deportivo La Coruna",
    "Real Betics": "Real Betis", "Racing Sant": "Racing Santander",
    "Real Real Madrid": "Real Madrid", "Sevilla FC": "Sevilla", "Deportivo Alaves": "Alaves",
    "Real Valladolid": "Valladolid",
}
START_YES = {"Y", "Yes", "Y*"}
NUM_COLS = ["TeamGoals", "OppGoals", "Minutes", "Goals", "Assists", "Shots", "SoT",
            "TacklesWon", "Interceptions", "SoTA", "GA", "Saves"]


def strip_accents(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).strip()


def canon_team(s):
    s = strip_accents(s)
    return TEAM_FIX.get(s, s)


def season_of(date):
    """Season label start-year: Aug-Dec -> that year, Jan-Jul -> previous year
    (La Liga 2019-20 finished on 19 July 2020, so July belongs to the old season)."""
    return np.where(date.dt.month >= 8, date.dt.year, date.dt.year - 1)


def load_players(player_dir):
    frames = []
    for path in glob.glob(os.path.join(player_dir, "*.csv")):
        if "SEASON_DATA" in os.path.basename(path).upper():
            continue
        try:
            x = pd.read_csv(path, encoding="utf-8")
        except Exception:
            x = pd.read_csv(path, encoding="latin1")
        x.columns = x.columns.str.strip()
        x["pkey"] = os.path.splitext(os.path.basename(path))[0].split(" - ")[0].strip()
        frames.append(x)
    a = pd.concat(frames, ignore_index=True)
    a["Date"] = pd.to_datetime(a["Date"], errors="coerce")
    a = a.dropna(subset=["Date"]).copy()
    for c in NUM_COLS:
        a[c] = pd.to_numeric(a[c], errors="coerce") if c in a.columns else np.nan
    a["Team_n"] = a["Team"].map(canon_team)
    a["Opp_n"] = a["Opponent"].map(canon_team)
    v = a["Venue"].astype(str).str.strip().str.lower()
    a["Venue_n"] = np.where(v.isin(["home", "h"]), "Home", np.where(v.isin(["away", "a"]), "Away", None))
    a["IsStart"] = a["Start"].isin(START_YES)
    a = a.drop_duplicates(subset=["pkey", "Date", "Team_n", "Opp_n"]).sort_values(["pkey", "Date"])
    return a.reset_index(drop=True)


def build_league_matches(a, competition="La Liga"):
    """One row per La Liga match (home, away, goals) rebuilt from both sides of every player row."""
    ll = a[(a["Competition"] == competition) & a["Venue_n"].notna()
           & a["TeamGoals"].notna() & a["OppGoals"].notna()].copy()
    home = ll["Venue_n"] == "Home"
    ll["Home"] = np.where(home, ll["Team_n"], ll["Opp_n"])
    ll["Away"] = np.where(home, ll["Opp_n"], ll["Team_n"])
    ll["HG"] = np.where(home, ll["TeamGoals"], ll["OppGoals"])
    ll["AG"] = np.where(home, ll["OppGoals"], ll["TeamGoals"])
    ll["Season"] = season_of(ll["Date"])
    # 1) one record per (date, home, away); `support` = number of player rows that report it
    m = (ll.groupby(["Date", "Season", "Home", "Away"])
           .agg(HG=("HG", lambda s: s.mode().iloc[0]), AG=("AG", lambda s: s.mode().iloc[0]),
                support=("pkey", "size")).reset_index())
    # 2) data-quality guard: two clubs cannot meet twice on one date with home/away swapped (a wrong
    #    Venue label in a single player file does that) -> keep the version with most supporting rows
    m["pair"] = [tuple(sorted(p)) for p in zip(m["Home"], m["Away"])]
    m = m.sort_values("support", ascending=False).drop_duplicates(subset=["Date", "pair"], keep="first")
    # 3) each fixture (home, away) is played once per season -> collapse remaining label/date noise
    m = m.drop_duplicates(subset=["Season", "Home", "Away"], keep="first").drop(columns=["pair", "support"])
    teams = set(m["Home"]).union(m["Away"])
    # keep only genuine La Liga clubs: they appear both as Home and as Away in >= 5 matches
    good = {t for t in teams if (m["Home"] == t).sum() >= 5 and (m["Away"] == t).sum() >= 5}
    m = m[m["Home"].isin(good) & m["Away"].isin(good)]
    return m.sort_values("Date").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# 2. TEAM STRENGTH RATINGS  (the "traditional" / statistical model)
#    online Poisson attack/defence ratings, updated after every match (Maher / Dixon-Coles style)
# ----------------------------------------------------------------------------------------------
class Ratings:
    def __init__(self, eta=0.05, kappa=0.75, mu=0.20, home_adv=0.25, promoted_prior=0.15):
        self.eta, self.kappa, self.mu, self.h, self.prom = eta, kappa, mu, home_adv, promoted_prior

    def fit(self, matches):
        """Runs through matches chronologically. Stores pre-match ratings for each match and a
        per-team history so ratings can be looked up 'as of' any date."""
        att, dfs, last_season = {}, {}, {}
        rows, hist = [], {}
        cur_season = None
        for r in matches.itertuples():
            if r.Season != cur_season:                       # regress to the mean at season start
                for t in list(att):
                    att[t] *= self.kappa; dfs[t] *= self.kappa
                cur_season = r.Season
            for t in (r.Home, r.Away):
                if t not in att:
                    att[t], dfs[t] = -self.prom, self.prom   # newly seen club: slightly weak
            lh = math.exp(self.mu + self.h + att[r.Home] + dfs[r.Away])
            la = math.exp(self.mu + att[r.Away] + dfs[r.Home])
            rows.append((att[r.Home], dfs[r.Home], att[r.Away], dfs[r.Away], lh, la))
            eh, ea = r.HG - lh, r.AG - la                    # gradient of Poisson log-likelihood
            att[r.Home] += self.eta * eh; dfs[r.Away] += self.eta * eh
            att[r.Away] += self.eta * ea; dfs[r.Home] += self.eta * ea
            for t in (r.Home, r.Away):
                hist.setdefault(t, []).append((r.Date, att[t], dfs[t], r.Season))
        out = matches.copy()
        out[["att_h", "dfs_h", "att_a", "dfs_a", "lam_h", "lam_a"]] = np.array(rows)
        self.pre = out
        self.hist = {t: pd.DataFrame(v, columns=["Date", "att", "dfs", "Season"]) for t, v in hist.items()}
        return out

    def asof(self, team, date):
        """Rating of `team` using only matches strictly before `date` (with season regression)."""
        h = self.hist.get(team)
        if h is None:
            return -self.prom, self.prom
        h = h[h["Date"] < date]
        if len(h) == 0:
            return -self.prom, self.prom
        last = h.iloc[-1]
        s_now = date.year if date.month >= 8 else date.year - 1
        k = self.kappa ** max(0, s_now - last["Season"])
        return last["att"] * k, last["dfs"] * k

    def lam(self, home, away, date):
        ah, dh = self.asof(home, date); aa, da = self.asof(away, date)
        return (math.exp(self.mu + self.h + ah + da), math.exp(self.mu + aa + dh))


# ----------------------------------------------------------------------------------------------
# 3. PLAYER STORE: rolling, strictly pre-match player statistics
# ----------------------------------------------------------------------------------------------
WINDOW = 20            # last 20 appearances of a player (any competition in the data)
SHRINK = 5.0           # shrink per-90 rates towards the league prior with 5 "pseudo-matches"
PRIOR = {"g90": 0.10, "a90": 0.07, "sh90": 0.95, "sot90": 0.33, "ti90": 2.2}


class PlayerStore:
    def __init__(self, a):
        a = a.sort_values(["pkey", "Date"]).copy()
        mins = a["Minutes"].fillna(0).clip(lower=0)
        a["_min"] = mins
        a["_g"] = a["Goals"].fillna(0); a["_a"] = a["Assists"].fillna(0)
        a["_shv"] = a["Shots"].notna().astype(float) * mins
        a["_sh"] = a["Shots"].fillna(0); a["_sot"] = a["SoT"].fillna(0)
        a["_tiv"] = (a["TacklesWon"].notna() & a["Interceptions"].notna()).astype(float) * mins
        a["_ti"] = a["TacklesWon"].fillna(0) + a["Interceptions"].fillna(0)
        a["_gf"] = a["TeamGoals"].fillna(np.nan); a["_ga"] = a["OppGoals"].fillna(np.nan)
        a["_gfv"] = a["TeamGoals"].notna().astype(float)
        a["_gf0"] = a["TeamGoals"].fillna(0); a["_ga0"] = a["OppGoals"].fillna(0)
        a["_saves"] = a["Saves"].fillna(0); a["_sota"] = a["SoTA"].fillna(0)
        a["_one"] = 1.0
        cols = ["_min", "_g", "_a", "_shv", "_sh", "_sot", "_tiv", "_ti", "_gfv", "_gf0", "_ga0",
                "_saves", "_sota", "_one"]
        roll = a.groupby("pkey")[cols].transform(lambda s: s.rolling(WINDOW, min_periods=1).sum())
        roll["pkey"] = a["pkey"].values; roll["Date"] = a["Date"].values
        self.after = {k: (g["Date"].values, g[cols].values) for k, g in roll.groupby("pkey")}
        self.cols = cols
        self.ix = {c: i for i, c in enumerate(cols)}
        self.names = set(self.after)

    def stats(self, pkey, date):
        """Stats of player using only appearances strictly before `date` (None if no history)."""
        if pkey not in self.after:
            return None
        d, v = self.after[pkey]
        i = np.searchsorted(d, np.datetime64(date), side="left") - 1
        if i < 0:
            return None
        r = v[i]; ix = self.ix
        mins = r[ix["_min"]]
        if r[ix["_one"]] < 3 or mins < 90:
            return None
        k = SHRINK
        def rate(num, den, prior):
            return (num + k * prior) / (den / 90.0 + k)
        out = {
            "g90": rate(r[ix["_g"]], mins, PRIOR["g90"]),
            "a90": rate(r[ix["_a"]], mins, PRIOR["a90"]),
            "sh90": rate(r[ix["_sh"]], r[ix["_shv"]], PRIOR["sh90"]) if r[ix["_shv"]] >= 90 else PRIOR["sh90"],
            "sot90": rate(r[ix["_sot"]], r[ix["_shv"]], PRIOR["sot90"]) if r[ix["_shv"]] >= 90 else PRIOR["sot90"],
            "ti90": rate(r[ix["_ti"]], r[ix["_tiv"]], PRIOR["ti90"]) if r[ix["_tiv"]] >= 90 else PRIOR["ti90"],
            "gf": r[ix["_gf0"]] / r[ix["_gfv"]] if r[ix["_gfv"]] > 0 else np.nan,
            "ga": r[ix["_ga0"]] / r[ix["_gfv"]] if r[ix["_gfv"]] > 0 else np.nan,
            "gk_save": (r[ix["_saves"]] / r[ix["_sota"]]) if r[ix["_sota"]] >= 20 else np.nan,
        }
        return out

    def xi_features(self, xi, date, prefix):
        """Aggregate the XI (list of pkeys) into team-level, pre-match features."""
        st = [s for s in (self.stats(p, date) for p in xi) if s is not None]
        f = {f"{prefix}_xi_n": len(st)}
        keys = ["g90", "a90", "sh90", "sot90", "ti90", "gf", "ga", "gk_save"]
        if len(st) < 5:
            f.update({f"{prefix}_xi_{k}": np.nan for k in keys}); return f
        scale = 11.0 / len(st)
        for k in ["g90", "a90", "sh90", "sot90", "ti90"]:      # additive: scale to a full XI
            f[f"{prefix}_xi_{k}"] = scale * np.sum([s[k] for s in st])
        for k in ["gf", "ga"]:                                  # averages
            vals = [s[k] for s in st if not np.isnan(s[k])]
            f[f"{prefix}_xi_{k}"] = float(np.mean(vals)) if vals else np.nan
        gk = [s["gk_save"] for s in st if not np.isnan(s["gk_save"])]
        f[f"{prefix}_xi_gk_save"] = float(np.max(gk)) if gk else np.nan
        return f


# ----------------------------------------------------------------------------------------------
# 4. TEAM-MATCH FEATURE TABLE (one row per team per match, everything pre-match)
# ----------------------------------------------------------------------------------------------
def team_form(matches, n=5):
    """Exponentially-weighted GF/GA over the previous n league matches (shift(1) => no leakage)."""
    long = pd.concat([
        matches.assign(Team=matches.Home, GF=matches.HG, GA=matches.AG, IsHome=1)[["Date", "Season", "Team", "GF", "GA", "IsHome", "Home", "Away"]],
        matches.assign(Team=matches.Away, GF=matches.AG, GA=matches.HG, IsHome=0)[["Date", "Season", "Team", "GF", "GA", "IsHome", "Home", "Away"]],
    ]).sort_values(["Team", "Date"])
    g = long.groupby("Team")
    for c in ["GF", "GA"]:
        long[f"{c}_f{n}"] = g[c].transform(lambda s: s.shift(1).ewm(span=n, min_periods=1).mean())
    long["GF_v"] = long.groupby(["Team", "IsHome"])["GF"].transform(lambda s: s.shift(1).ewm(span=n, min_periods=1).mean())
    long["GA_v"] = long.groupby(["Team", "IsHome"])["GA"].transform(lambda s: s.shift(1).ewm(span=n, min_periods=1).mean())
    return long


def asof_form(long, team, date, n=5):
    h = long[(long.Team == team) & (long.Date < date)].tail(40)
    if len(h) == 0:
        return dict(gf=np.nan, ga=np.nan)
    return dict(gf=h.GF.ewm(span=n).mean().iloc[-1], ga=h.GA.ewm(span=n).mean().iloc[-1])


FEATURES = ["is_home", "log_lam_r", "T_att", "T_dfs", "O_att", "O_dfs",
            "T_gf5", "T_ga5", "O_gf5", "O_ga5", "T_gfv", "O_gav",
            "T_xi_g90", "T_xi_a90", "T_xi_sh90", "T_xi_sot90", "T_xi_gf", "T_xi_ga",
            "O_xi_ti90", "O_xi_ga", "O_xi_gf", "O_xi_g90", "O_xi_gk_save"]
XI_FEATURES = [f for f in FEATURES if "_xi_" in f]
BASE_FEATURES = [f for f in FEATURES if "_xi_" not in f]


def build_rows(matches_pre, long, store, starters):
    """matches_pre: output of Ratings.fit (pre-match ratings). starters: dict (team,date)->[pkey]."""
    lf = long.set_index(["Team", "Date"])
    rows = []
    for r in matches_pre.itertuples():
        for side in ("h", "a"):
            T, O = (r.Home, r.Away) if side == "h" else (r.Away, r.Home)
            xiT = starters.get((T, r.Date), []); xiO = starters.get((O, r.Date), [])
            fT = lf.loc[(T, r.Date)]; fO = lf.loc[(O, r.Date)]
            if isinstance(fT, pd.DataFrame): fT = fT.iloc[0]
            if isinstance(fO, pd.DataFrame): fO = fO.iloc[0]
            row = dict(Date=r.Date, Season=r.Season, Team=T, Opp=O, is_home=int(side == "h"),
                       GF=r.HG if side == "h" else r.AG, GA=r.AG if side == "h" else r.HG,
                       lam_r=r.lam_h if side == "h" else r.lam_a,
                       T_att=getattr(r, f"att_{side}"), T_dfs=getattr(r, f"dfs_{side}"),
                       O_att=getattr(r, "att_a" if side == "h" else "att_h"),
                       O_dfs=getattr(r, "dfs_a" if side == "h" else "dfs_h"),
                       T_gf5=fT["GF_f5"], T_ga5=fT["GA_f5"], O_gf5=fO["GF_f5"], O_ga5=fO["GA_f5"],
                       T_gfv=fT["GF_v"], O_gav=fO["GA_v"])
            row["log_lam_r"] = math.log(row["lam_r"])
            row.update(store.xi_features(xiT, r.Date, "T")); row.update(store.xi_features(xiO, r.Date, "O"))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 5. SCORELINE DISTRIBUTION: Poisson + Dixon-Coles low-score correction, outcome calibration
# ----------------------------------------------------------------------------------------------
MAXG = 6


def pois_pmf(lam, kmax=MAXG):
    k = np.arange(kmax + 1)
    from scipy.special import gammaln
    return np.exp(-lam + k * np.log(lam) - gammaln(k + 1))


def dc_tau(i, j, lh, la, rho):
    if i == 0 and j == 0: return 1 - lh * la * rho
    if i == 0 and j == 1: return 1 + lh * rho
    if i == 1 and j == 0: return 1 + la * rho
    if i == 1 and j == 1: return 1 - rho
    return 1.0


def scoreline_matrix_v2(lh, la, rho=0.0, kmax=MAXG):
    """Rows = home goals, columns = away goals. Dixon-Coles corrected, renormalised."""
    m = np.outer(pois_pmf(lh, kmax), pois_pmf(la, kmax))
    for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        m[i, j] *= dc_tau(i, j, lh, la, rho)
    m = np.clip(m, 1e-12, None)
    return m / m.sum()


def outcome_probs(m):
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])   # H, D, A


def calibrate(p, temp=1.0, draw_boost=1.0):
    """p = (H, D, A). temp>1 flattens, <1 sharpens; draw_boost rescales the draw probability."""
    q = np.asarray(p, float) ** (1.0 / temp)
    q[1] *= draw_boost
    return q / q.sum()


# ----------------------------------------------------------------------------------------------
# 6. FULL MODEL (fit once, predict any match from a chosen Playing XI)
# ----------------------------------------------------------------------------------------------
CONFIG = dict(
    eta=0.016, kappa=0.9, promoted_prior=0.15,     # rating dynamics   (tuned on seasons 2020-2023)
    blend={"trad": 0.4, "glm": 0.3, "rf": 0.3},    # final xG = 0.4*ratings + 0.3*GLM + 0.3*RF
    rho=-0.05,                                      # Dixon-Coles low-score correction
    retrain="match",                                # refit ML layer before every prediction date
    first_train_season=2017,
    rf=dict(n_estimators=200, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=-1),
    glm_alpha=1.0,
)
ML_FEATURES = BASE_FEATURES + [f for f in XI_FEATURES if "gk_save" not in f]


class ModelV2:
    def __init__(self, player_dir, cfg=None):
        self.cfg = {**CONFIG, **(cfg or {})}
        self.players = load_players(player_dir)
        m = build_league_matches(self.players)
        self.matches = m[m.Season >= 2012].reset_index(drop=True)
        tr = self.matches[self.matches.Season <= 2019]          # fixed league constants (pre-2020 only)
        self.mu = math.log(tr.AG.mean()); self.h = math.log(tr.HG.mean() / tr.AG.mean())
        self.ratings = Ratings(self.cfg["eta"], self.cfg["kappa"], self.mu, self.h, self.cfg["promoted_prior"])
        pre = self.ratings.fit(self.matches)
        self.store = PlayerStore(self.players)
        st = self.players[(self.players.Competition == "La Liga") & self.players.IsStart]
        self.starters = st.groupby(["Team_n", "Date"]).pkey.apply(list).to_dict()
        self.long = team_form(self.matches)
        self.rows = build_rows(pre[pre.Season >= 2016].reset_index(drop=True), self.long, self.store, self.starters)
        self._cache = {}

    # ---- ML layer ----------------------------------------------------------------------------
    def _train(self, date):
        """Fit GLM + RF on all team-matches strictly before `date` (or before the start of its month
        when cfg['retrain'] == 'month', which is just a speed-up for large back-tests)."""
        key = pd.Timestamp(date)
        if self.cfg.get("retrain") == "month":
            key = key.replace(day=1)
        if key in self._cache:
            return self._cache[key]
        c = self.cfg
        tr = self.rows[(self.rows.Date < key) & (self.rows.Season >= c["first_train_season"])]
        med = tr[ML_FEATURES].median().fillna(0)
        X = tr[ML_FEATURES].fillna(med).values
        sc = StandardScaler().fit(X)
        glm = PoissonRegressor(alpha=c["glm_alpha"], max_iter=500).fit(sc.transform(X), tr.GF)
        rf = RandomForestRegressor(**c["rf"]).fit(X, tr.GF)
        self._cache = {key: (med, sc, glm, rf)}                  # keep only the latest model
        return self._cache[key]

    def team_features(self, team, opp, date, is_home, xi_team, xi_opp):
        date = pd.Timestamp(date)
        aT, dT = self.ratings.asof(team, date); aO, dO = self.ratings.asof(opp, date)
        lam_r = math.exp(self.mu + (self.h if is_home else 0.0) + aT + dO)
        fT = form_asof(self.long, team, date, is_home); fO = form_asof(self.long, opp, date, not is_home)
        row = dict(is_home=int(is_home), log_lam_r=math.log(lam_r), T_att=aT, T_dfs=dT, O_att=aO, O_dfs=dO,
                   T_gf5=fT["gf"], T_ga5=fT["ga"], O_gf5=fO["gf"], O_ga5=fO["ga"], T_gfv=fT["gfv"], O_gav=fO["gav"])
        row.update(self.store.xi_features(xi_team, date, "T")); row.update(self.store.xi_features(xi_opp, date, "O"))
        return lam_r, row

    def expected_goals(self, team, opp, date, is_home, xi_team, xi_opp):
        lam_r, row = self.team_features(team, opp, date, is_home, xi_team, xi_opp)
        med, sc, glm, rf = self._train(date)
        x = pd.DataFrame([row]).reindex(columns=ML_FEATURES).fillna(med).values
        lam_glm = float(glm.predict(sc.transform(x))[0]); lam_rf = max(float(rf.predict(x)[0]), 0.05)
        w = self.cfg["blend"]
        lam = w["trad"] * lam_r + w["glm"] * lam_glm + w["rf"] * lam_rf
        return max(lam, 0.1), dict(trad=lam_r, glm=lam_glm, rf=lam_rf)

    # ---- public API (same return keys as v1.predict_match) ---------------------------------------
    def predict_match(self, home_team, away_team, home_xi, away_xi, match_date):
        d = pd.Timestamp(match_date)
        home_team, away_team = canon_team(home_team), canon_team(away_team)   # accept app-style names
        lh, ch = self.expected_goals(home_team, away_team, d, True, home_xi, away_xi)
        la, ca = self.expected_goals(away_team, home_team, d, False, away_xi, home_xi)
        m = scoreline_matrix_v2(lh, la, self.cfg["rho"])
        p = outcome_probs(m)
        k = int(np.argmax(p))                                    # predicted outcome = most probable outcome
        mask = {0: np.tril(np.ones_like(m), -1), 1: np.eye(m.shape[0]), 2: np.triu(np.ones_like(m), 1)}[k]
        i, j = np.unravel_index(np.argmax(m * mask), m.shape)    # most probable scoreline *within* that outcome
        order = np.argsort(-m, axis=None)[:5]
        top5 = [(f"{o // m.shape[1]}-{o % m.shape[1]}", round(float(m.flat[o]) * 100, 2)) for o in order]
        return {"xg_home": lh, "xg_away": la, "home_win": round(p[0] * 100, 1), "draw": round(p[1] * 100, 1),
                "away_win": round(p[2] * 100, 1), "top5": top5, "matrix": m, "pred_outcome": "HDA"[k],
                "pred_score": f"{i}-{j}", "home_team": home_team, "away_team": away_team,
                "components_home": ch, "components_away": ca}


def form_asof(long, team, date, is_home, n=5):
    """Same quantities as team_form(), but evaluated for an arbitrary (team, date)."""
    h = long[(long.Team == team) & (long.Date < date)].tail(60)
    if len(h) == 0:
        return dict(gf=np.nan, ga=np.nan, gfv=np.nan, gav=np.nan)
    hv = h[h.IsHome == int(is_home)]
    return dict(gf=h.GF.ewm(span=n).mean().iloc[-1], ga=h.GA.ewm(span=n).mean().iloc[-1],
                gfv=hv.GF.ewm(span=n).mean().iloc[-1] if len(hv) else np.nan,
                gav=hv.GA.ewm(span=n).mean().iloc[-1] if len(hv) else np.nan)

# ==============================================================================================
#  APP INTERFACE: same function name, arguments and result keys as v1, so app.py is unchanged
# ==============================================================================================
_MODEL = None


def get_model():
    """Fit the v2 model on first use and reuse it (restart the app after changing player CSVs)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = ModelV2(PLAYER_DATA_DIR)
    return _MODEL


def predict_match(players_dict, home_team, away_team,
                  home_xi, away_xi, match_date, season):
    # players_dict and season are kept for app.py compatibility; v2 reads the CSVs itself
    r = get_model().predict_match(home_team, away_team, home_xi, away_xi, match_date)
    r["xg_home"], r["xg_away"] = round(float(r["xg_home"]), 3), round(float(r["xg_away"]), 3)
    for k in ("home_win", "draw", "away_win"):
        r[k] = float(r[k])
    r["home_team"], r["away_team"] = home_team, away_team
    return r
