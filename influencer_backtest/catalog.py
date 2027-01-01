"""Maps every sourced influencer strategy (catalog/raw_*.json, 141 entries) to a
runnable engine spec: (family, params). Discretionary methods use a faithful
rules-based PROXY; a handful that need feeds/logic outside this harness (weekend
gaps, dual-index SMT, pure discipline/overlay rules) are flagged testable=False.

Scoping note: our real data is ES+YM 1-min. London/Asia *entry-window* strategies
are traded in their US-retail-realistic form -- during the NY session, using the
overnight (Asia/London) range as the reference level being swept/broken. That is
how a $1k US retail account would actually trade them.
"""
import glob, json, os

# ET minute-of-day windows
NY_AM   = (570, 690)   # 09:30-11:30
NY_AM1  = (570, 660)   # 09:30-11:00
SB_AM   = (600, 660)   # 10:00-11:00  AM Silver Bullet
SB_PM   = (840, 900)   # 14:00-15:00  PM Silver Bullet
OPEN2H  = (570, 690)
LDN_CLS = (600, 720)   # 10:00-12:00  London-close reversal
PWR_HR  = (900, 960)   # 15:00-16:00  power hour
FULL    = (570, 940)

# GRID rows: (source_name, influencer, family, params, testable, note)
GRID = [
 # ---------------- CLASSIC (32) ----------------
 ("Rayner Teo MAEE","Rayner Teo","ma_pullback",dict(ma=50,target_R=2.0),True,""),
 ("Rayner Teo Pullback Trend 20EMA","Rayner Teo","ma_pullback",dict(ma=20,target_R=2.0),True,""),
 ("Rayner Teo Breakout w/ Buildup","Rayner Teo","donchian",dict(n=20,target_R=2.0),True,""),
 ("Rayner Teo 200-MA Bounce","Rayner Teo","ma_pullback",dict(ma=200,target_R=2.0),True,""),
 ("Mark Fisher ACD","Mark Fisher","orb",dict(or_min=30,target_R=2.0),True,"A-level break ~ OR break"),
 ("Classic 30-min ORB","(classic)","orb",dict(or_min=30,target_R=1.5),True,""),
 ("Toby Crabel NR7+ORB","Toby Crabel","orb",dict(or_min=30,target_R=2.0),True,"NR7 daily filter dropped"),
 ("London Breakout (Asian range)","(classic FX)","range_break",dict(hi_key="asia_hi",lo_key="asia_lo",window=NY_AM),True,"NY-session form"),
 ("5-3-1 Forex Rule","(classic FX)",None,None,False,"discipline rule, not a trade signal"),
 ("Camarilla H3/L3 Reversal","(classic)","range_fade",dict(hi_key="cam_h3",lo_key="cam_l3",target_key="P"),True,""),
 ("Camarilla H4/L4 Breakout","(classic)","range_break",dict(hi_key="cam_h4",lo_key="cam_l4"),True,""),
 ("Floor Pivot Bounce S1/R1","(classic)","range_fade",dict(hi_key="R1",lo_key="S1",target_key="P"),True,""),
 ("Floor Pivot Breakout R1/S1","(classic)","range_break",dict(hi_key="R1",lo_key="S1"),True,""),
 ("TheStrat 2-1-2 Reversal","Rob Smith","inside_bar",dict(target_R=2.0),True,""),
 ("TheStrat 3-1-2 Reversal","Rob Smith","inside_bar",dict(target_R=2.0),True,"outside->inside->break proxy"),
 ("TheStrat Inside-Bar Breakout","Rob Smith","inside_bar",dict(target_R=1.5),True,""),
 ("Al Brooks H2 Second-Entry","Al Brooks","ma_pullback",dict(ma=20,target_R=2.0),True,""),
 ("Al Brooks Wedge / 3-Push","Al Brooks","nbar_reversal",dict(nbars=3,target_R=1.5),True,"3-push -> reversal proxy"),
 ("9/20 EMA Crossover","(classic)","ema_cross",dict(fast=9,slow=20,target_R=2.0),True,""),
 ("MACD Zero-Line Cross","(classic)","ema_cross",dict(fast=12,slow=26,target_R=2.0),True,"MACD>0 ~ 12/26 cross"),
 ("MACD Signal-Line Cross","(classic)","ema_cross",dict(fast=12,slow=26,target_R=1.5),True,"signal-cross proxy"),
 ("Bollinger Band Mean Reversion","(classic)","bollinger",dict(n=20,k=2.0,mode="revert"),True,""),
 ("Bollinger Squeeze Breakout","(classic)","bollinger",dict(n=20,k=2.0,mode="squeeze",target_R=2.0),True,""),
 ("Connors RSI(2) Mean Reversion","Larry Connors","rsi_meanrev",dict(n=2,lo=10,hi=90,trend_ma=200),True,""),
 ("Turtle 20-Day Donchian","Dennis/Faith","donchian",dict(n=20,target_R=2.0),True,"intraday proxy"),
 ("Supertrend Flip","(classic)","ema_cross",dict(fast=9,slow=20,target_R=2.0),True,"trend-flip proxy"),
 ("Ichimoku Cloud Breakout","(classic)","ema_cross",dict(fast=9,slow=26,target_R=2.0),True,"cloud-break proxy"),
 ("Heikin-Ashi Trend Flip","(classic)","ema_cross",dict(fast=5,slow=20,target_R=2.0),True,"HA-flip proxy"),
 ("VWAP Mean-Reversion Bounce","(classic)","vwap_reversion",dict(k_sd=2.0),True,""),
 ("Three-Bar Reversal","(classic)","nbar_reversal",dict(nbars=2,target_R=1.5),True,""),
 ("Inside-Bar Breakout (generic)","(classic)","inside_bar",dict(target_R=2.0),True,""),
 ("Linda Raschke Holy Grail","Linda Raschke","ma_pullback",dict(ma=20,target_R=1.5),True,"ADX filter dropped"),

 # ---------------- ICT (26) ----------------
 ("ict_silver_bullet_london","ICT","sweep_reversal",dict(ref="asia",window=SB_AM),True,"London->NY form"),
 ("ict_silver_bullet_am","ICT","fvg_entry",dict(kz=SB_AM),True,""),
 ("ict_silver_bullet_pm","ICT","fvg_entry",dict(kz=SB_PM),True,""),
 ("ict_2022_mentorship_model","ICT","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,""),
 ("ict_judas_swing","ICT","sweep_reversal",dict(ref="opening_range",window=NY_AM),True,""),
 ("ict_power_of_three","ICT","open_bias",dict(ref="midnight_open"),True,"AMD daily proxy"),
 ("ict_ote","ICT","fvg_entry",dict(kz=NY_AM),True,"OTE retrace proxy"),
 ("ict_order_block","ICT","fvg_entry",dict(kz=FULL),True,""),
 ("ict_fvg_entry","ICT","fvg_entry",dict(kz=FULL),True,""),
 ("ict_turtle_soup","ICT","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,""),
 ("ict_unicorn_model","ICT","fvg_entry",dict(kz=NY_AM),True,"breaker+FVG proxy"),
 ("ict_breaker_block","ICT","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"proxy"),
 ("ict_smt_divergence","ICT",None,None,False,"needs dual-index SMT engine"),
 ("ict_nwog","ICT",None,None,False,"weekend gap + overnight hold"),
 ("ict_ndog","ICT",None,None,False,"overnight gap + hold"),
 ("ict_midnight_open_bias","ICT","open_bias",dict(ref="midnight_open"),True,""),
 ("ict_true_day_open","ICT","open_bias",dict(ref="pdc"),True,"18:00 open ~ prior settle proxy"),
 ("ict_mmbm","ICT","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"buy-model proxy"),
 ("ict_mmsm","ICT","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"sell-model proxy"),
 ("ict_cbdr_stdev","ICT",None,None,False,"CBDR SD projection not in level set"),
 ("ict_london_close_reversal","ICT","sweep_reversal",dict(ref="opening_range",window=LDN_CLS),True,""),
 ("ict_venom_model","ICT","sweep_reversal",dict(ref="opening_range",window=NY_AM),True,"venom box~OR"),
 ("ict_osok","ICT","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,"one-shot"),
 ("ict_asian_range_breakout","ICT","range_break",dict(hi_key="asia_hi",lo_key="asia_lo",window=NY_AM),True,""),
 ("ict_liquidity_raid_return","ICT","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,""),
 ("ict_breakaway_gap","ICT","fvg_entry",dict(kz=FULL),True,"displacement+FVG continuation"),

 # ---------------- MOMENTUM (16) ----------------
 ("warrior_gap_and_go","Ross Cameron","orb",dict(or_min=5,target_R=2.0),True,""),
 ("warrior_micro_pullback","Ross Cameron","momentum_pullback",dict(target_R=2.0),True,""),
 ("warrior_abcd","Ross Cameron","momentum_pullback",dict(target_R=2.0),True,""),
 ("warrior_bull_flag","Ross Cameron","donchian",dict(n=10,target_R=2.0),True,"flag breakout"),
 ("warrior_red_to_green","Ross Cameron","vwap_break",dict(target_R=2.0),True,"prior-close/vwap reclaim"),
 ("aziz_vwap_reversal","Andrew Aziz","vwap_reversion",dict(k_sd=2.0),True,""),
 ("aziz_vwap_false_break","Andrew Aziz","vwap_reversion",dict(k_sd=1.5),True,""),
 ("aziz_orb_5m","Andrew Aziz","orb",dict(or_min=5,target_R=2.0),True,""),
 ("velez_2bar_reversal","Oliver Velez","nbar_reversal",dict(nbars=2,target_R=1.5),True,""),
 ("velez_pristine_gap","Oliver Velez","nbar_reversal",dict(nbars=2,target_R=1.5),True,"gap-fade proxy"),
 ("qullamaggie_orb","Qullamaggie","orb",dict(or_min=5,target_R=2.0),True,""),
 ("qullamaggie_episodic_pivot","Qullamaggie","orb",dict(or_min=5,target_R=3.0),True,""),
 ("humbled_momentum_vwap","Humbled Trader","ma_pullback",dict(ma=20,target_R=2.0),True,"vwap-pullback proxy"),
 ("minervini_vcp_break","Mark Minervini","donchian",dict(n=15,target_R=2.0),True,"pivot break proxy"),
 ("underground_fade_the_pop","N. Michaud","nbar_reversal",dict(nbars=3,target_R=1.5),True,"exhaustion short"),
 ("minor_first_pullback_open_drive","(momentum)","momentum_pullback",dict(target_R=2.0),True,""),

 # ---------------- SCALP (22) ----------------
 ("20-Minute Trader Secret","20-min trader","orb",dict(or_min=20,target_R=1.5),True,"undisclosed; ORB proxy"),
 ("Nasdaq Open 15-min OR","(scalp)","orb",dict(or_min=15,target_R=2.0),True,""),
 ("VWAP Pullback Trend Continuation","(scalp)","ma_pullback",dict(ma=21,target_R=2.0),True,"vwap+9/21 proxy"),
 ("VWAP+LevelII Opening Momentum","(scalp)","vwap_break",dict(target_R=2.0),True,""),
 ("ORB Cheat-Sheet 5/15","(scalp)","orb",dict(or_min=5,target_R=1.5),True,""),
 ("Anchored VWAP Bounce","(scalp)","vwap_reversion",dict(k_sd=1.5),True,""),
 ("70-tick 20-EMA Range Break","(scalp)","donchian",dict(n=10,target_R=1.5),True,"tick->1m proxy"),
 ("Double Doji Break","(scalp)","inside_bar",dict(target_R=1.5),True,"small-body proxy"),
 ("Second Break With-Trend","(scalp)","momentum_pullback",dict(target_R=2.0),True,""),
 ("NNFX Algorithm","No Nonsense Forex",None,None,False,"daily swing, overnight hold, multi-indicator"),
 ("5-8-13 Fib EMA Cross","(scalp)","ema_cross",dict(fast=5,slow=13,target_R=2.0),True,""),
 ("9/21 EMA 1-min Scalp","(scalp)","ema_cross",dict(fast=9,slow=21,target_R=1.5),True,""),
 ("9/21 EMA + StochRSI","(scalp)","ema_cross",dict(fast=9,slow=21,target_R=2.0),True,"stoch filter dropped"),
 ("VWAP Reclaim Scalp","(scalp)","vwap_break",dict(target_R=1.5),True,""),
 ("First VWAP Bounce","(scalp)","ma_pullback",dict(ma=20,target_R=2.0),True,"vwap-pullback proxy"),
 ("VWAP Break-and-Hold","(scalp)","vwap_break",dict(target_R=2.0),True,""),
 ("Failed VWAP Reclaim (short)","(scalp)","vwap_break",dict(target_R=1.5),True,"two-sided"),
 ("5-EMA Reversal Scalp","(scalp)","nbar_reversal",dict(nbars=2,target_R=1.5),True,"5EMA proxy"),
 ("Fib 61.8% Retrace Scalp","(scalp)","fvg_entry",dict(kz=NY_AM),True,"fib retrace proxy"),
 ("MA Crossover + RSI Filter","(scalp)","ema_cross",dict(fast=9,slow=21,target_R=2.0),True,"RSI filter dropped"),
 ("Supply/Demand Set-and-Forget","(scalp)","ma_pullback",dict(ma=50,target_R=2.0),True,"zone-limit proxy"),
 ("Triple EMA 9/21/50 Pullback","(scalp)","ma_pullback",dict(ma=21,target_R=2.0),True,"trend50 gate"),

 # ---------------- SMC (24) ----------------
 ("SMC ICT 2022 Model","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,""),
 ("SMC Silver Bullet 10-11","(SMC)","fvg_entry",dict(kz=SB_AM),True,""),
 ("SMC Judas Swing","(SMC)","sweep_reversal",dict(ref="opening_range",window=NY_AM),True,""),
 ("SMC Turtle Soup","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,""),
 ("SMC Unicorn Model","(SMC)","fvg_entry",dict(kz=NY_AM),True,""),
 ("SMC OTE 0.62-0.79","(SMC)","fvg_entry",dict(kz=NY_AM),True,"OTE proxy"),
 ("SMC Premium/Discount Range","(SMC)","vwap_reversion",dict(k_sd=1.5),True,"discount/premium proxy"),
 ("SMC Power of Three/Quarterly","(SMC)","open_bias",dict(ref="midnight_open"),True,""),
 ("SMC Asian-Range Breakout","Casper SMC","range_break",dict(hi_key="asia_hi",lo_key="asia_lo",window=NY_AM),True,""),
 ("SMC BOS Continuation OB","(SMC)","fvg_entry",dict(kz=FULL),True,"OB continuation proxy"),
 ("SMC CHoCH Reversal OB","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"proxy"),
 ("SMC Order Block + FVG (Photon)","Photon Trading","fvg_entry",dict(kz=NY_AM),True,""),
 ("SMC Liquidity Grab + MSS","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,""),
 ("SMC Inducement + Sweep (IDM)","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"proxy"),
 ("SMC Supply/Demand + Pin/Engulf","(SMC)","ma_pullback",dict(ma=50,target_R=2.0),True,"zone proxy"),
 ("SMC RSI Divergence + TL Break","Steven Hart","rsi_meanrev",dict(n=14,lo=30,hi=70,trend_ma=50),True,"divergence proxy"),
 ("SMC ORB + VWAP Confluence","(SMC)","orb",dict(or_min=15,target_R=2.0),True,""),
 ("SMC PDH/PDL Sweep Reversal","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,""),
 ("SMC Casper Range-Expansion","Casper SMC","range_break",dict(hi_key="asia_hi",lo_key="asia_lo",window=NY_AM),True,"proxy"),
 ("SMC FOUS4 Momentum Breakout","Cameron Fous","donchian",dict(n=15,target_R=2.0),True,"asc-triangle proxy"),
 ("SMC Breaker-Block Retest","(SMC)","fvg_entry",dict(kz=FULL),True,"proxy"),
 ("SMC FVG Mitigation Continuation","(SMC)","fvg_entry",dict(kz=FULL),True,""),
 ("SMC Market-Maker Model","(SMC)","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"proxy"),
 ("SMC Trendline Break + Retest","(SMC)","ma_pullback",dict(ma=50,target_R=2.0),True,"proxy"),

 # ---------------- TJR (21) ----------------
 ("tjr_core_sweep_displacement_retrace","TJR","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,"flagship"),
 ("tjr_ny_open_one_trade_a_day","TJR","sweep_reversal",dict(ref="opening_range",window=NY_AM),True,""),
 ("tjr_asia_range_sweep_mss_fvg","TJR","sweep_reversal",dict(ref="asia",window=NY_AM),True,""),
 ("tjr_london_judas_fakeout","TJR","sweep_reversal",dict(ref="asia",window=NY_AM),True,"London->NY"),
 ("tjr_3_candle_amd_model","TJR","sweep_reversal",dict(ref="opening_range",window=NY_AM),True,"AMD proxy"),
 ("tjr_daily_bias_htf_structure","TJR",None,None,False,"directional filter, not an entry"),
 ("tjr_pdh_pdl_draw_on_liquidity","TJR","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,""),
 ("tjr_order_block_entry","TJR","fvg_entry",dict(kz=FULL),True,""),
 ("tjr_fvg_retrace_entry","TJR","fvg_entry",dict(kz=FULL),True,""),
 ("tjr_three_confirmation_stack","TJR","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,"sweep+BOS+OB"),
 ("tjr_smt_divergence_nq_es","TJR",None,None,False,"dual-index SMT engine out of scope"),
 ("tjr_cisd_entry","TJR","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,"CISD proxy"),
 ("tjr_equal_highs_lows_sweep","TJR","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,"proxy"),
 ("tjr_discount_premium_filter","TJR",None,None,False,"location filter overlay"),
 ("tjr_power_of_three_daily","TJR","open_bias",dict(ref="midnight_open"),True,""),
 ("tjr_turtle_soup_failed_breakout","TJR","sweep_reversal",dict(ref="pdh_pdl",window=FULL),True,""),
 ("tjr_silver_bullet_time_windows","TJR","fvg_entry",dict(kz=SB_AM),True,""),
 ("tjr_bos_reversal_first_confirmation","TJR","sweep_reversal",dict(ref="pdh_pdl",window=NY_AM),True,""),
 ("tjr_ny_reversal_continuation","TJR","sweep_reversal",dict(ref="asia",window=NY_AM),True,""),
 ("tjr_power_hour_pm","TJR","sweep_reversal",dict(ref="pdh_pdl",window=PWR_HR),True,""),
 ("tjr_liquidity_target_management","TJR",None,None,False,"management overlay, not an entry"),
]


def raw_count():
    n = 0
    for f in glob.glob(os.path.join(os.path.dirname(__file__), "catalog", "raw_*.json")):
        n += len(json.load(open(f)))
    return n


def specs():
    """Return list of dicts with a stable id + everything the runner needs."""
    out = []
    for i, (src, inf, fam, p, testable, note) in enumerate(GRID):
        sid = f"S{i:03d}"
        out.append(dict(id=sid, src=src, influencer=inf, family=fam,
                        params=(p or {}), testable=testable, note=note))
    return out


if __name__ == "__main__":
    g = specs()
    fams = {}
    for s in g:
        fams[s["family"]] = fams.get(s["family"], 0) + 1
    print(f"raw sourced entries : {raw_count()}")
    print(f"grid specs          : {len(g)}")
    print(f"testable            : {sum(s['testable'] for s in g)}")
    print(f"not testable        : {sum(not s['testable'] for s in g)}")
    print("by family:")
    for k, v in sorted(fams.items(), key=lambda x: -x[1]):
        print(f"  {str(k):18} {v}")
