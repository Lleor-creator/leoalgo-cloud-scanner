import os
import json
import urllib.request
import urllib.parse
from datetime import datetime, timedelta, timezone
import MetaTrader5 as mt5

try:
    from leoalgo_live_mt5 import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
except Exception:
    TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
    TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
DAYS_BACK = 7

def send_tg(text: str) -> None:
    if "YOUR_TELEGRAM" in TELEGRAM_TOKEN or "YOUR_TELEGRAM" in TELEGRAM_CHAT_ID:
        print("Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID before sending.")
        print(text)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
    }).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        resp.read()

def main() -> None:
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        acct = mt5.account_info()
        if acct is None:
            raise RuntimeError("Could not read MT5 account info.")

        now_utc = datetime.now(timezone.utc)
        start_utc = now_utc - timedelta(days=DAYS_BACK)

        deals = mt5.history_deals_get(start_utc, now_utc) or []
        # Only actual closed trade deals (entry == OUT or INOUT)
        closed = [
            d for d in deals
            if d.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT)
            and d.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL)
        ]

        # Group by position_id so partial TPs count cleanly as one trade
        positions = {}
        for d in closed:
            pnl = d.profit + d.swap + d.commission
            pid = d.position_id
            if pid not in positions:
                positions[pid] = {"symbol": d.symbol, "pnl": 0.0}
            positions[pid]["pnl"] += pnl

        trades = list(positions.values())
        total = len(trades)
        wins = [t for t in trades if t["pnl"] > 0.05]
        losses = [t for t in trades if t["pnl"] < -0.05]
        bes = [t for t in trades if -0.05 <= t["pnl"] <= 0.05]

        net_pnl = sum(t["pnl"] for t in trades)
        start_bal = acct.balance - net_pnl
        pct = (net_pnl / start_bal * 100.0) if start_bal > 0 else 0.0
        win_rate = (len(wins) / total * 100.0) if total > 0 else 0.0

        best = max(trades, key=lambda t: t["pnl"]) if trades else None
        worst = min(trades, key=lambda t: t["pnl"]) if trades else None
        open_pos = mt5.positions_get() or []

        lines = [
            f"<b>📊 LeoAlgo Weekly Recap</b>",
            f"<i>{start_utc.strftime('%d %b')} – {now_utc.strftime('%d %b %Y')} (UTC)</i>",
            "",
            f"<b>Account #{acct.login}</b>",
            f"• Start Balance: <code>${start_bal:,.2f}</code>",
            f"• End Balance: <code>${acct.balance:,.2f}</code>",
            f"• Equity: <code>${acct.equity:,.2f}</code>",
            f"• Net P/L: <b>{net_pnl:+,.2f} {acct.currency} ({pct:+.2f}%)</b>",
            "",
            f"<b>Trades ({total})</b>",
            f"• Wins: {len(wins)} | Losses: {len(losses)} | BE: {len(bes)}",
            f"• Win Rate: <b>{win_rate:.1f}%</b>",
        ]

        if best:
            lines.append(f"• Best: {best['symbol']} ({best['pnl']:+.2f})")
        if worst:
            lines.append(f"• Worst: {worst['symbol']} ({worst['pnl']:+.2f})")

        lines.append(f"• Open Positions: {len(open_pos)}")
        msg = "\n".join(lines)
        send_tg(msg)
        print("Weekly report sent.")
    finally:
        mt5.shutdown()

if __name__ == "__main__":
    main()
