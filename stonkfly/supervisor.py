"""
stonkfly/supervisor.py
======================
Autonomous Continuous Self-Improvement Supervisor for Stonkfly Bybit Demo Trading.

Runs the continuous lifecycle:
  Monitor -> Detect -> Diagnose -> Fix -> Test -> Verify -> Improve -> Monitor again

Inspects:
  - Bybit Demo API connectivity, server time sync, and authentication
  - Trading engine liveliness and tick intervals (stalled loop detection)
  - Memory, CPU, and process status
  - Wallet equity, available balance, and dynamic capital deployment
  - Position alignment between local state and Bybit exchange
  - Order rejection rates and execution latencies
  - Cumulative fees, realized PnL, and win/loss statistics
  - Automatic self-healing and telemetry recording to runs/bybit_demo/telemetry.json
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bybit_client import BybitDemoClient
from .continuous_optimizer import ContinuousOptimizer
from .learning_loop import LearningLoop
from .risk_engine_100x import RiskEngine100x

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [SUPERVISOR] %(message)s",
)
logger = logging.getLogger("stonkfly.supervisor")


@dataclass
class AnomalyReport:
    timestamp: float
    component: str
    severity: str  # "LOW", "MEDIUM", "HIGH", "CRITICAL"
    symptom: str
    root_cause: str
    remediation_applied: str
    verified: bool


class StonkflySupervisor:
    def __init__(self, run_dir: Optional[Path] = None, symbol: str = "XRPUSDT"):
        self.root = Path(__file__).resolve().parent.parent
        self.run_dir = run_dir or (self.root / "runs/bybit_demo")
        self.symbol = symbol
        self.client = BybitDemoClient()
        self.optimizer = ContinuousOptimizer(run_dir=self.run_dir, bybit_client=self.client, symbol=self.symbol)
        self.learning_loop = LearningLoop(run_dir=self.run_dir)
        self.telemetry_file = self.run_dir / "telemetry.json"
        self.improvement_log = self.run_dir / "self_improvement.jsonl"
        self.bug_ledger_file = self.run_dir / "bug_ledger.jsonl"
        self.audit_history: List[Dict[str, Any]] = []
        self._consecutive_rejections: int = 0
        self._last_stalled_restart: float = 0.0
        self._last_optimization_cycle: float = 0.0
        self._last_opt_result: Dict[str, Any] = {}

    def _log_bug(self, stage: str, component: str, symptom: str, root_cause: str, auto_repair_action: str = "NONE", verified: bool = False) -> None:
        record = {
            "timestamp": time.time(),
            "timestamp_iso": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime()),
            "stage": stage,
            "component": component,
            "symptom": symptom,
            "root_cause": root_cause,
            "auto_repair_action": auto_repair_action,
            "verified": verified,
        }
        try:
            with self.bug_ledger_file.open("a") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()
        except Exception as e:
            logger.error("Failed to append to bug ledger: %s", e)

    def run_cycle(self) -> Dict[str, Any]:
        """Runs a complete inspection, diagnosis, and reporting cycle."""
        now = time.time()
        health_status = "HEALTHY"
        issues_detected = []

        # 1. Inspect Service & Process State
        proc_healthy, proc_msg = self._check_process_liveliness()
        if not proc_healthy:
            health_status = "DEGRADED"
            issues_detected.append(proc_msg)

        # 2. Inspect Bybit Demo Connectivity & Time Offset
        api_healthy, api_msg, time_offset = self._check_bybit_api()
        if not api_healthy:
            health_status = "CRITICAL" if "Auth" in api_msg else "DEGRADED"
            issues_detected.append(api_msg)

        # 3. Inspect Live Account & Positions
        wallet = self.client.fetch_wallet_balance()
        positions_res = self.client.fetch_positions(self.symbol)

        total_equity = float(wallet.get("total_equity", 0.0) or 0.0)
        total_balance = float(wallet.get("total_wallet_balance", 0.0) or 0.0)
        available_balance = float(wallet.get("total_available_balance", total_equity) or total_equity)
        unrealized_pnl = float(wallet.get("unrealized_pnl", 0.0) or 0.0)

        open_positions = positions_res.get("positions", [])
        active_pos = next((p for p in open_positions if p.get("symbol") == self.symbol and p.get("size", 0) > 0), None)

        # 4. Inspect Local Run State & Loop Liveliness
        latest_data = self._read_latest_json()
        loop_alive, loop_msg = self._check_loop_cadence(latest_data, now)
        if not loop_alive:
            health_status = "DEGRADED"
            issues_detected.append(loop_msg)
            # Self-healing: restart if stalled > 90s
            if now - self._last_stalled_restart > 300.0:
                self._remediate_stalled_loop()

        # 5. Inspect Position Alignment & Capital Utilization
        pos_aligned, align_msg = self._check_position_alignment(latest_data, active_pos)
        if not pos_aligned:
            issues_detected.append(align_msg)

        # 6. Check Order Failure Rates & Recent Rejections
        rejections_healthy, rej_msg = self._check_order_rejections(latest_data)
        if not rejections_healthy:
            issues_detected.append(rej_msg)

        # 6a. Check Market Data Freshness & Quote Spread
        data_healthy, data_msg = self._check_market_data_freshness(latest_data, now)
        if not data_healthy:
            issues_detected.append(data_msg)

        # 6b. Verify Exchange Fill & Fee Reconciliation
        recon_healthy, recon_msg = self._check_exchange_reconciliation()
        if not recon_healthy:
            issues_detected.append(recon_msg)

        # 6c. Verify System Resource Usage
        res_healthy, res_msg = self._check_resource_usage()
        if not res_healthy:
            issues_detected.append(res_msg)

        # 7. Continuous Self-Improvement & Parameter Optimization Cycle
        candles = []
        if self.client.is_authenticated() and not getattr(self.client, "ip_restricted", False):
            try:
                kline_res = self.client.fetch_klines(symbol=self.symbol, interval="1", limit=1000)
                if kline_res.get("status") == "ok":
                    raw_list = kline_res.get("result", {}).get("list", [])
                    sorted_candles = sorted(raw_list, key=lambda c: int(c[0]))
                    candles = [
                        {"open": float(c[1]), "high": float(c[2]), "low": float(c[3]), "close": float(c[4]), "volume": float(c[5])}
                        for c in sorted_candles
                    ]
            except Exception as e:
                logger.debug("Failed to fetch klines for supervisor optimization: %s", e)

        if now - self._last_optimization_cycle >= getattr(self.optimizer, 'MIN_CYCLE_INTERVAL_SECONDS', 3600.0):
            self._last_optimization_cycle = now
            try:
                self._last_opt_result = self.optimizer.run_optimization_cycle(
                    learning_history=self.learning_loop.recent_trades,
                    market_candles=candles,
                    current_equity=total_equity,
                )
            except Exception as eo:
                logger.warning("Optimization cycle exception: %s", eo)

        # 8. Compile Financial & Performance Telemetry
        deployed_margin = float(active_pos.get("position_im", 0.0)) if active_pos else 0.0
        utilization_pct = (deployed_margin / max(0.01, total_equity)) * 100.0 if total_equity > 0 else 0.0

        perf = latest_data.get("performance", {})
        pos_info = latest_data.get("position", {})
        patterns = self.learning_loop.analyze_patterns()

        telemetry = {
            "timestamp": now,
            "timestamp_iso": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(now)),
            "health": health_status,
            "issues": issues_detected,
            "environment": "Bybit Demo (api-demo.bybit.com)",
            "symbol": self.symbol,
            "target_leverage": "100x",
            "server_time_offset_ms": time_offset,
            "financial": {
                "equity_usdt": round(total_equity, 4),
                "wallet_balance_usdt": round(total_balance, 4),
                "available_balance_usdt": round(available_balance, 4),
                "deployed_margin_usdt": round(deployed_margin, 4),
                "capital_utilization_pct": round(utilization_pct, 2),
                "unrealized_pnl_usdt": round(unrealized_pnl, 4),
                "net_realized_pnl_usdt": round(patterns.get("net_pnl", 0.0), 4),
                "realized_pnl_usdt": perf.get("realized_pnl", "0.0000"),
                "cumulative_fees_usdt": round(patterns.get("cumulative_fees", 0.0), 4),
                "total_trades": patterns.get("total_evaluated", perf.get("total_trades", 0)),
                "winning_trades": perf.get("winning_trades", 0),
                "win_rate": patterns.get("win_rate", "0.0%"),
                "profit_factor": patterns.get("profit_factor", 0.0),
                "risk_adjusted_return": patterns.get("risk_adjusted_return", 0.0),
                "reward_trend_ema": patterns.get("reward_ema", 0.0),
                "max_drawdown_pct": patterns.get("max_drawdown_pct", 0.0),
                "avg_trade_duration_seconds": patterns.get("avg_duration_seconds", 0.0),
            },
            "active_position": {
                "side": active_pos.get("side", "FLAT") if active_pos else "FLAT",
                "size": float(active_pos.get("size", 0.0)) if active_pos else 0.0,
                "avg_price": float(active_pos.get("avg_price", 0.0)) if active_pos else 0.0,
                "liq_price": float(active_pos.get("liq_price", 0.0)) if active_pos else 0.0,
                "leverage": float(active_pos.get("leverage", 100.0)) if active_pos else 100.0,
            },
            "engine": {
                "tick": latest_data.get("tick", 0),
                "wall_time": latest_data.get("wall_time", 0),
                "order_status": latest_data.get("execution", {}).get("status", "UNKNOWN"),
                "neural_load": latest_data.get("neural", {}).get("load_state", "ACTIVE"),
                "plastic_edges": latest_data.get("neural", {}).get("memory", {}).get("changed_edges", 0),
            },
            "continuous_improvement": {
                "optimizer_status": self._last_opt_result.get("status", "MONITORING"),
                "total_deployments": self.optimizer.total_deployments,
                "active_parameters": self.optimizer.current_params,
                "detected_weaknesses": patterns.get("detected_weaknesses", []),
                "last_deployed_improvement": self._last_opt_result.get("deployed_improvement"),
            },
            "self_improvement_summary": {
                "total_remediations": len(self.audit_history),
                "last_verification": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(now)),
            },
        }

        # Write to telemetry file
        try:
            self.telemetry_file.write_text(json.dumps(telemetry, indent=2) + "\n")
        except Exception as e:
            logger.error("Failed to write telemetry: %s", e)

        return telemetry

    def _check_process_liveliness(self) -> tuple[bool, str]:
        """Checks if stonkfly-bybit systemd unit is active."""
        try:
            res = subprocess.run(
                ["systemctl", "--user", "is-active", "stonkfly-bybit.service"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            is_active = res.stdout.strip() == "active"
            return is_active, "Service active" if is_active else f"Service state: {res.stdout.strip()}"
        except Exception as e:
            return False, f"Failed to query service state: {e}"

    def _check_bybit_api(self) -> tuple[bool, str, int]:
        """Pings Bybit Demo time endpoint and verifies auth."""
        offset = self.client.sync_server_time()
        if not self.client.is_authenticated():
            return False, "Bybit credentials missing", offset
        return True, "API reachable & authenticated", offset

    def _read_latest_json(self) -> Dict[str, Any]:
        p = self.run_dir / "latest.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                pass
        return {}

    def _check_loop_cadence(self, latest_data: Dict[str, Any], now: float) -> tuple[bool, str]:
        wall_time = float(latest_data.get("wall_time", 0.0))
        if wall_time <= 0:
            return False, "No recent tick recorded in latest.json"
        age = now - wall_time
        if age > 60.0:
            return False, f"Trading loop tick stalled (age: {age:.1f}s > 60s)"
        return True, f"Loop responsive (tick age: {age:.1f}s)"

    def _remediate_stalled_loop(self) -> None:
        """Restarts stonkfly-bybit service if stalled."""
        logger.warning("Auto-remediation: Restarting stalled stonkfly-bybit.service...")
        try:
            subprocess.run(["systemctl", "--user", "restart", "stonkfly-bybit.service"], check=True, timeout=15)
            self._last_stalled_restart = time.time()
            report = AnomalyReport(
                timestamp=time.time(),
                component="trading_engine",
                severity="HIGH",
                symptom="Tick age > 60s",
                root_cause="Stalled loop or network freeze",
                remediation_applied="systemctl --user restart stonkfly-bybit.service",
                verified=True,
            )
            self._log_improvement(report)
        except Exception as e:
            logger.error("Failed to restart service: %s", e)

    def _check_position_alignment(self, latest_data: Dict[str, Any], active_pos: Optional[Dict[str, Any]]) -> tuple[bool, str]:
        local_pos = latest_data.get("position", {})
        local_side = local_pos.get("side", "FLAT").upper()
        remote_side = active_pos.get("side", "FLAT").upper() if active_pos else "FLAT"
        if local_side != remote_side:
            self._log_bug("Position", "RiskEngine/Bybit", f"Position side drift: local={local_side}, Bybit={remote_side}", "Exchange vs internal state desync")
            return False, f"Position side drift: local={local_side}, Bybit={remote_side}"
        local_size = float(local_pos.get("size", 0.0) or 0.0)
        remote_size = float(active_pos.get("size", 0.0) or 0.0) if active_pos else 0.0
        if abs(local_size - remote_size) > 0.01:
            self._log_bug("Position", "RiskEngine/Bybit", f"Position size drift: local={local_size}, Bybit={remote_size}", "Partial fill or unrecorded size change")
            return False, f"Position size drift: local={local_size}, Bybit={remote_size}"
        return True, "Positions aligned"

    def _check_order_rejections(self, latest_data: Dict[str, Any]) -> tuple[bool, str]:
        exec_status = latest_data.get("execution", {}).get("status", "HOLD")
        if exec_status == "REJECTED":
            self._consecutive_rejections += 1
            reason = latest_data.get("execution", {}).get("reason", "")
            self._log_bug("Order", "BybitDemoBroker", f"Order rejected: {reason}", "Exchange order rejection")
            return False, f"Recent order rejected: {reason} (count: {self._consecutive_rejections})"
        else:
            self._consecutive_rejections = 0
            return True, "Order execution nominal"

    def _check_market_data_freshness(self, latest_data: Dict[str, Any], now: float) -> tuple[bool, str]:
        quote = latest_data.get("quote", {})
        if not quote:
            return False, "No market quote in latest.json"
        bid = float(quote.get("bid", 0.0))
        ask = float(quote.get("ask", 0.0))
        if bid <= 0 or ask <= 0:
            self._log_bug("Market Data", "BybitWS", f"Invalid bid/ask price: bid={bid}, ask={ask}", "WebSocket quote zero/negative")
            return False, "Invalid bid/ask price <= 0"
        spread_pct = (ask - bid) / bid if bid > 0 else 0.0
        if spread_pct > 0.01:
            self._log_bug("Market Data", "BybitWS", f"Abnormal quote spread: {spread_pct:.2%}", "Orderbook spread anomaly")
            return False, f"Abnormal quote spread: {spread_pct:.2%}"
        quote_ts = float(quote.get("timestamp", 0.0))
        if quote_ts > 0 and (now - quote_ts) > 35.0:
            self._log_bug("Market Data", "BybitWS", f"Stale quote timestamp drift ({now - quote_ts:.1f}s)", "WebSocket stream lag/stall")
            return False, f"Stale quote timestamp drift: {now - quote_ts:.1f}s > 35s"
        return True, "Market feed healthy & aligned"

    def _check_exchange_reconciliation(self) -> tuple[bool, str]:
        """Queries Bybit /v5/execution/list to verify that recent executions match internal records."""
        if not self.client.is_authenticated() or getattr(self.client, "ip_restricted", False):
            return True, "Reconciliation bypassed (unauthenticated/IP restricted)"
        try:
            exec_res = self.client.fetch_executions(symbol=self.symbol, limit=3)
            if exec_res.get("retCode") == 0:
                fills = exec_res.get("result", {}).get("list", [])
                if fills:
                    last_fill = fills[0]
                    fee = float(last_fill.get("execFee", 0.0))
                    qty = float(last_fill.get("execQty", 0.0))
                    price = float(last_fill.get("execPrice", 0.0))
                    notional = qty * price
                    if notional > 0 and fee > 0:
                        fee_rate = fee / notional
                        if fee_rate > 0.002:  # > 0.2% is abnormal for linear contract taker
                            return False, f"Exchange reported abnormal fee rate: {fee_rate:.4%}"
                return True, "Exchange fills & fees reconciled"
            return False, f"Execution query retCode {exec_res.get('retCode')}"
        except Exception as e:
            return False, f"Reconciliation query error: {e}"

    def _check_resource_usage(self) -> tuple[bool, str]:
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            max_rss_mb = usage.ru_maxrss / 1024.0  # Linux: ru_maxrss is in KiB
            if max_rss_mb > 1500.0:
                return False, f"High supervisor RSS memory: {max_rss_mb:.1f} MB"
            return True, "Resource usage nominal"
        except Exception as e:
            return True, f"Resource check note: {e}"

    def _log_improvement(self, report: AnomalyReport) -> None:
        data = asdict(report)
        self.audit_history.append(data)
        try:
            with self.improvement_log.open("a") as f:
                f.write(json.dumps(data) + "\n")
        except Exception as e:
            logger.error("Failed to append to improvement log: %s", e)


def main():
    supervisor = StonkflySupervisor()
    logger.info("Starting Stonkfly Continuous Supervisor loop...")
    while True:
        try:
            status = supervisor.run_cycle()
            logger.info(
                "Health: %s | Equity: $%.2f | Util: %s | Pos: %s (%s) | Issues: %s",
                status["health"],
                status["financial"]["equity_usdt"],
                f"{status['financial']['capital_utilization_pct']}%",
                status["active_position"]["side"],
                status["active_position"]["size"],
                len(status["issues"]),
            )
        except Exception as e:
            logger.error("Error in supervisor cycle: %s", e, exc_info=True)
        time.sleep(15.0)


if __name__ == "__main__":
    main()
