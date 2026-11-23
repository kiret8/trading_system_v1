# Broker Independence — implementation plan

## Goal

Make the existing two-strategy MT5 deployment usable across supported MT5 brokers and account profiles without changing the Trend Following Breakout or David Paul Reverse strategy rules.

This work is isolated on `feature/broker-independence`. It must not be merged into the deployment branch until the complete test suite and a controlled multi-broker validation pass.

## Implementation progress — 2026-11-23

- The read-only diagnostic was run against the existing IC Markets demo terminal (account login suffix `6991`, server `ICMarketsSC-Demo`). It confirmed the observed MT5 account mode is Demo and that the active instrument is `XAUUSD`, with `currency_base=XAU`, `currency_profit=USD`, full trade mode, 2 digits, 0.01 tick size/value USD 1.00, contract size 100, and volume step 0.01.
- In one live snapshot, the raw tick epoch interpreted as UTC was approximately two hours ahead of current UTC, while the existing IC Markets converter produced a timestamp within about one second of current UTC. This is useful evidence for the existing IC Markets-specific conversion, but it is only one snapshot; it does not settle the UTC-vs-server-wall-clock question for other brokers or all DST boundaries.
- An opt-in Gold/USD symbol resolver is being implemented on this branch. It rejects contradictory base/profit currency metadata, requires a unique highest-confidence candidate, validates tradability and contract/filling metadata, selects hidden symbols in Market Watch, and pins the chosen symbol in state/audit. It refuses an automatic switch when the persisted symbol differs or existing positions/orders use another symbol.
- The CLI option is `--auto-gold-symbol`. Without this option, the existing explicit `--symbol XAUUSD` behavior remains unchanged.
- Resolver and runner integration tests passed in the laptop Python 3.12.10 environment on 2026-11-23: 57 passed, 32 warnings. Compilation and `git diff --check` also passed. The warnings are existing Pandas deprecations in analysis feature modules.
- No Broker Independence code has been merged into the active deployment branch. The desktop demo bot continues to run from `demo-mt5-two-strategy-deployment`.

## Account profile implementation progress — 2026-11-23

- Added `--account-profile demo|live|funded`, defaulting to `demo` for backward compatibility.
- The selected profile is stored separately from MT5's observed `ACCOUNT_TRADE_MODE`. Demo requires MT5 Demo; Live requires MT5 Real; Funded may be represented by MT5 Demo or Real. Contest is not accepted.
- Account login, server, and selected profile are pinned in the state file. A change requires an explicit, reviewed state/configuration migration rather than silently switching profiles.
- The existing `--live` flag remains the separate, explicit order-submission switch. When enabled, the runner now requires MT5 account `trade_allowed=True`, `trade_expert=True`, terminal `connected=True`, terminal `trade_allowed=True`, and `tradeapi_disabled=False`. Live profile can be validated in dry-run or enabled with the explicit switch after broker validation.
- Funded profile is currently dry-run only. It refuses `--live` until firm/program-specific daily-loss and overall-drawdown controls are implemented, configured from verified programme rules, and tested.
- New account-profile, runner-pinning, and MT5 trade-permission tests have been added; these tests still require execution in the laptop worktree.

## Existing behavior confirmed in the deployment code

- The live risk manager already reads current account equity for each sizing decision. Risk amount is `equity * risk_fraction`; volume is then calculated through the connected terminal's `order_calc_profit` and symbol volume rules.
- The deployment baseline currently verifies Demo mode only. This feature branch adds a manually selected Demo/Live/Funded profile check while keeping MT5's observed Demo/Contest/Real mode separate.
- The state file pins the account login and server. Keep this protection; extend it with the selected account profile and broker configuration rather than removing identity checks.
- The configured trade symbol defaults to `XAUUSD`. `ensure_symbol()` selects that exact name if it is not visible; it does not search broker symbols.
- The default timestamp profile is `ICMarkets`. The bar and tick conversion paths use an IC Markets-specific server-wall-clock conversion, with DST handling.
- The execution layer reads symbol digits, filling mode, and broker-calculated P/L, but it still receives one configured symbol name.

## Target account model

Keep two concepts separate:

1. **Observed MT5 account mode** — what the terminal reports (Demo, Contest, or Real).
2. **Operator-selected account profile** — Demo, Live, or Funded.

Funded is an operator/business profile, not a dependable MT5 `trade_mode` value. A funded account may be surfaced through different terminal modes depending on the firm's infrastructure. The profile must therefore be selected during account registration and stored with the pinned login/server identity.

The account profile may choose additional guardrails, but must never disable core safety checks:
- account identity must match the saved login/server;
- account and terminal must allow trading when order submission is enabled;
- symbol must be tradable and its contract/volume rules must be valid;
- risk is calculated from current equity;
- existing stop-loss and aggregate open-risk checks remain active;
- Live/Funded order submission remains an explicit operator action (the existing `--live` switch is not silently enabled).

The selected Funded profile should later carry firm/program-specific limits (daily loss, overall drawdown, weekend/news restrictions, and any other verified rules). These values must be configured from the actual program rules, not guessed from the firm name.

## Target instrument model

Support both:
- an explicit symbol override, e.g. `--symbol XAUUSD.a`;
- an opt-in automatic Gold/USD resolver.

Automatic resolution should inspect `symbols_get()` metadata and rank candidates using `currency_base`, `currency_profit`, `description`, `path`, and name. It must not blindly strip suffixes or simply choose the first string containing GOLD/XAU. Automatic selection requires explicit `currency_base=XAU` and `currency_profit=USD`; missing or contradictory currency metadata requires an operator-supplied `--symbol`.

Selection rules:
- prefer a unique exact/metadata-confirmed XAU/USD instrument;
- if no candidate or multiple equally plausible candidates remain, stop and require an explicit symbol;
- after selection, validate trade mode, digits/point, tick size, contract size, volume min/max/step, and supported filling mode;
- select the resolved instrument in Market Watch and persist the resolved symbol in the account configuration/audit.

The sizing layer should continue using the broker's `order_calc_profit` and live symbol volume rules, rather than hardcoded contract assumptions.

## Timestamp and broker clock — explicit policy, mandatory broker validation

Do **not** generalize the IC Markets conversion by guessing another broker's UTC offset.

Keep two independent settings:

1. **Timestamp mode** (`--mt5-timestamp-mode`):
   - `utc_epoch`: interpret the numeric MT5 timestamp directly as a Unix UTC epoch.
   - `broker_wall_clock`: interpret the decoded epoch fields as naive broker clock time, then localize them using the server timezone.
2. **Broker server timezone** (`--mt5-server-timezone`):
   - `ICMarkets`: the existing compatibility profile with its tested GMT+2/GMT+3 DST calendar.
   - An IANA timezone such as `Europe/Athens`, only when the broker wall-clock convention has been independently confirmed.

The official MetaTrader Python documentation specifies UTC for returned tick/bar data. Recent community reports also describe feeds where raw values appear aligned to broker server time. A host-clock comparison is diagnostic evidence, not automatic proof. Therefore, do not silently auto-detect or guess a timestamp mode. Verify the host clock independently, run the read-only diagnostic, inspect consecutive tick and M5 samples, and explicitly select the matching mode for each broker.

The existing default remains `broker_wall_clock + ICMarkets` solely for backward compatibility with the validated IC Markets deployment behavior. Other broker profiles must be set explicitly after validation. Both settings are pinned in the runner state; changing either requires an explicit, reviewed state/configuration migration.

The diagnostic script `scripts/diagnose_mt5_broker_profile.py`:
- reads account/terminal metadata and symbol specifications;
- reads a tick and recent M5 bars;
- displays raw epoch values as UTC alongside a wall-clock conversion using the requested `--server-timezone`;
- reports freshness deltas against the host's UTC clock (which must be verified independently);
- sends no orders and changes no trading configuration.

After the diagnostic, choose an explicit timestamp policy based on observed evidence:
- documented UTC timestamps (no broker offset conversion), or
- a narrowly scoped legacy/vendor compatibility converter, with a pinned DST rule and tests.

If timestamp interpretation is uncertain or the feed is stale, the runner must fail closed for new entries. Position management and attached broker-side stops must not be disturbed by this research change.

## Broker capability profile

Read broker facts from MT5 whenever possible:
- company/server and account metadata;
- symbol contract size, tick size/value, digits, volume limits/step;
- trade mode, order/filling capabilities;
- current quotes and broker-calculated profit.

Keep only genuinely non-discoverable behavior in a broker profile. Do not treat the Market Watch display clock as proof of the timestamp semantics returned by the Python API.

This phase supports MT5 brokers. Other platforms (cTrader, DXtrade, etc.) require separate execution adapters and are out of scope.

## Rollout sequence

1. Run the read-only broker/time diagnostic on the existing IC Markets demo terminal.
2. Implement and test automatic Gold/USD symbol resolution.
3. Refactor account verification to use the manually selected profile while preserving pinned account identity and live-order safeguards.
4. Define explicit timestamp policy only after diagnostic evidence is reviewed.
5. Run unit tests, then controlled demo tests on a second MT5 broker/account.
6. Promote changes by reviewed PR. Never update the currently running demo process in place.

## Acceptance criteria

- No changes to strategy signals, SL/TP rules, or trailing calculations.
- Equity-based risk and order-calc-profit sizing remain intact.
- Wrong account login/server is still rejected.
- Demo, Live, and Funded profiles are represented independently of MT5's Demo/Contest/Real enum.
- Ambiguous symbol detection never silently selects an instrument.
- Timestamp handling is covered by explicit UTC-epoch and broker-wall-clock modes, DST, stale-tick, and broker compatibility tests.
- The timestamp mode and broker server timezone are pinned in state and cannot silently change across restarts.
- The current IC Markets demo deployment stays unchanged until explicit promotion and controlled restart.
