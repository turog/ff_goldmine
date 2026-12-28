"""Top Yahoo fantasy football streamers: available players, last week's points, this week's opponent DvP.

Setup:  pip install yfpy nflreadpy
.env:   YAHOO_CONSUMER_KEY=...  YAHOO_CONSUMER_SECRET=...  YAHOO_LEAGUE_ID=...
Run:    python yahoo_streamers.py [--week 17] [--pos QB TE DEF] [--top 10] [--ppr 0.5]
"""
import argparse
import os
from pathlib import Path

import nflreadpy as nfl
import polars as pl
from dotenv import load_dotenv
from yfpy.exceptions import YahooFantasySportsDataNotFound
from yfpy.query import YahooFantasySportsQuery

API = "https://fantasysports.yahooapis.com/fantasy/v2"
TEAM_FIX = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS"}  # Yahoo -> nflverse
OUT = {"O", "IR", "IR-R", "PUP-R", "PUP-P", "NFI-R", "SUSP", "NA"}


def available_players(yahoo, league_key, pos, week, count=25):
    """Free agents + waivers at a position, best scorers of `week` first, scored with your league's settings."""
    url = (f"{API}/league/{league_key}/players;status=A;position={pos};sort=PTS;"
           f"sort_type=week;sort_week={week};count={count}/stats;type=week;week={week}")
    try:
        players = yahoo.query(url, ["league", "players"])
    except YahooFantasySportsDataNotFound:
        return []
    return players if isinstance(players, list) else [players["player"]]  # yfpy unwraps single results


def opponents(sched, week):
    games = sched.filter(pl.col("week") == week).select("home_team", "away_team").rows()
    return {h: (a, "vs") for h, a in games} | {a: (h, "@") for h, a in games}


def dvp(season, week, ppr, sched):
    """{(opponent, pos): (avg fantasy pts allowed per game, rank, matchup factor)}; rank 1 = softest."""
    past = (pl.col("season_type") == "REG") & (pl.col("week") < week)
    c = pl.col

    p = nfl.load_player_stats(season).filter(past)
    fg = 3 * c("fg_made") + c("fg_made_40_49") + 2 * (c("fg_made_50_59") + c("fg_made_60_")) + c("pat_made")
    skill = p.select(
        "week", opp="opponent_team", pos=c("position").replace("FB", "RB"),
        pts=pl.when(c("position") == "K").then(fg).otherwise(c("fantasy_points") + ppr * c("receptions")),
    ).filter(c("pos").is_in(["QB", "RB", "WR", "TE", "K"]))

    # For DEF, "DvP" is how many points an offense gives up to opposing D/STs (Yahoo default scoring)
    scores = sched.filter(c("home_score").is_not_null())
    allowed = pl.concat([scores.select("week", team="home_team", pa="away_score"),
                         scores.select("week", team="away_team", pa="home_score")])
    pa_pts = (pl.when(c("pa") == 0).then(10).when(c("pa") <= 6).then(7).when(c("pa") <= 13).then(4)
              .when(c("pa") <= 20).then(1).when(c("pa") <= 27).then(0).when(c("pa") <= 34).then(-1).otherwise(-4))
    tds = c("def_tds") + c("fumble_recovery_tds") + c("special_teams_tds")
    dst = nfl.load_team_stats(season).filter(past).join(allowed, on=["week", "team"]).select(
        "week", opp="opponent_team", pos=pl.lit("DEF"),
        pts=c("def_sacks") + 2 * (c("def_interceptions") + c("fumble_recovery_opp") + c("def_safeties"))
        + 2 * (c("def_punt_blocks") + c("def_fg_blocks") + c("def_pat_blocks")) + 6 * tds + pa_pts)

    allg = pl.concat([d.with_columns(c("pts").cast(pl.Float64)) for d in (skill, dst)])
    games = allg.group_by("opp").agg(g=c("week").n_unique())
    table = (allg.group_by("opp", "pos").agg(c("pts").sum()).join(games, on="opp")
             .with_columns(avg=c("pts") / c("g"))
             .with_columns(rank=c("avg").rank("min", descending=True).over("pos"),
                           factor=c("avg") / c("avg").mean().over("pos")))
    return {(r["opp"], r["pos"]): (r["avg"], r["rank"], r["factor"]) for r in table.iter_rows(named=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, help="week to stream for (default: Yahoo's current week)")
    ap.add_argument("--pos", nargs="+", default=["QB", "RB", "WR", "TE", "K", "DEF"])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--ppr", type=float, default=0.5, help="points per reception used for DvP")
    args = ap.parse_args()

    load_dotenv(Path(".env"))
    yahoo = YahooFantasySportsQuery(os.environ["YAHOO_LEAGUE_ID"], "nfl", env_file_location=Path("."),
                                    save_token_data_to_env_file=True)
    league = yahoo.get_league_metadata()
    week, season = args.week or int(league.current_week), int(league.season)
    if week < 2:
        raise SystemExit("Needs at least one completed week.")

    sched = nfl.load_schedules(season).filter(pl.col("game_type") == "REG")
    matchups, defense = opponents(sched, week), dvp(season, week, args.ppr, sched)

    for pos in args.pos:
        rows = []
        for p in available_players(yahoo, league.league_key, pos, week - 1):
            team = p.editorial_team_abbr.upper()
            opp, loc = matchups.get(TEAM_FIX.get(team, team), (None, None))
            if p.status in OUT or (opp, pos) not in defense:  # injured or on bye
                continue
            avg, rank, factor = defense[opp, pos]
            pts = p.player_points_value
            rows.append((pts * factor, p.full_name, team, p.status or "", pts, f"{loc} {opp}", avg, rank))

        print(f"\n{pos} - Week {week} (DvP rank 1 = softest matchup)")
        print(f"{'Player':<24}{'Team':<5}{'Inj':<5}{f'Wk{week - 1}':>6}  {'Opp':<8}{'DvP':>5}{'Rank':>6}{'Score':>7}")
        for score, name, team, inj, pts, opp, avg, rank in sorted(rows, reverse=True)[:args.top]:
            print(f"{name:<24}{team:<5}{inj:<5}{pts:>6.1f}  {opp:<8}{avg:>5.1f}{rank:>6}{score:>7.1f}")


if __name__ == "__main__":
    main()
