# MachineMitra Control Room (backend + AI dashboard)

## Start
1. Laptop: join Wi-Fi **MachineMitra** (password 12345678).
2. Double-click **run.bat**. The dashboard opens at http://localhost:8000
3. Every second the backend reads http://192.168.4.1/data and stores it in `machinemitra.db`.

## Train the AI (real data)
1. AI tab: run the machine normally, press `normal`, wait 1-2 min, press STOP.
2. Record each fault you can create safely the same way: imbalance (small weight taped
   off-centre on the shaft), looseness (loosen the mount), overload (brake the shaft lightly),
   overheating (hair dryer on the motor).
3. Press **Train model**: accuracy on held-out data (last 30% of every recording is never
   trained on), precision/recall per fault, confusion matrix, AI vs on-device rules, and an
   Isolation Forest trained on normal data only.

## Manual mode
Monitor + record only: no alerts, no automatic stop (burning-smell cut-off stays on for fire
safety). Every "would have stopped" moment is logged and shown in Insights.

## Maintenance log & insights
Log repairs (component, defect, action, technician, parts, downtime, cost). Insights shows
repeat failures, average days between failures, repeat rate per technician (same part failed
again within 30 days) and what the sensors showed 24 h before each failure.

## Test without hardware
`run_simulator.bat` = SIMULATED data in a separate database (red banner). Simulated accuracy
means nothing. Only present accuracy trained on real recordings.

## Pre-trained AI (public datasets)
Trained automatically at start-up from `data/` (a few seconds), re-tested every time:
- **Bearing model**: CWRU Bearing Data Center (12 kHz drive end, normal + inner/ball/outer race
  faults, 4 loads), converted by `tools/cwru_features.py` into the ESP32's own 1 kHz pattern
  features. Leave-one-load-out: ~99.6% healthy-vs-fault; fault *location* only ~52%, so only
  fault yes/no is reported.
- **Process model**: AI4I 2020 (UCI, 10,000 records). Balanced accuracy ~70% (heat 88%,
  power 89%, overstrain 71% recall; tool wear is random and not predictable).
The live dashboard shows both next to your own locally-trained model.

## Editing
Machines tab (names and limits sent to the ESP32, choose the active machine, start/stop),
Maintenance tab (edit/delete repairs), AI tab (re-label or delete recordings).
