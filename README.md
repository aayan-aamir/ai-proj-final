# Seat Review | Two-recording classroom edition

Extract the entire ZIP and open the extracted folder in VS Code. Keep both staged recordings private.

## Run in class

* Before class, double-click setup.bat once with internet and 64-bit Python 3.11 or 3.12 installed. The installer creates a local .venv and runs four tests.
* Open run-demo.bat and choose 1 for E-D2 or 2 for E-C. It recomputes the predictions and opens the result in your browser. The browser needs access to the raw folder. Press N to jump to the next alert, or click an interval. Space toggles playback.
* The classroom demo reads the full silent recording in raw. The MP4 inputs retain the original video streams and sideways orientation. The player automatically rotates them. The model runs offline before playback.
* Every run creates a new folder under runs with review.html, events.csv and scores.csv. Use the following PowerShell commands from the extracted folder to produce the full annotated MP4 as well. Omit --mp4 to launch the player faster.

```powershell
.\.venv\Scripts\python.exe present.py E-D2 --mp4
.\.venv\Scripts\python.exe present.py E-C --mp4
```

## Explain it

Open Viva-Guide.html. Start with present.py, then network.py, detector.py and hmm.py. The CNN scores movement from differences against the first 20 seconds. The HMM selects sustained intervals using Viterbi. Each interval takes its label from the highest average non-routine CNN score. Its timer measures elapsed playback time since the predicted start. The overlay identifies a seat region. There is no eye tracking or judgment of intent.

The trained weights in model/seat.pt used E-A, E-C, E-D2 and E-E. E-B and E-F were outside the fit. The two examples demonstrate the workflow on training recordings. See summary.csv for all six and after180.csv for the separate early-training experiment. The classroom package includes only two raw recordings. For re-training or evaluating all takes use the complete source recordings as described in the original project package. AI-assisted educational prototype.
