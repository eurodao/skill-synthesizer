# Demo understanding service

HTTP service for Whisper (faster-whisper) and MediaPipe pose/hand, in its own venv
with its own `uv.lock`.

## Run

```bash
bash services/speech_pose_and_hand_models/run.sh   # http://127.0.0.1:9800; installs missing packages and models
```

Whisper falls back to the CPU unless you install cuBLAS and cuDNN 9 for CUDA 12 separately.

Env overrides: `PORT`, `HOST`, `WHISPER_MODEL` (default `large-v3-turbo`),
`WHISPER_DEVICE` (`auto`|`cuda`|`cpu`), `WHISPER_COMPUTE_TYPE` (`default`→int8),
`WHISPER_VAD_FILTER` (silence detection; unset or `1` on, `0` off).

`GET /healthz` returns HTTP 200 with `{"status": "ok", "version": "<loaded version>"}`
once the service accepts requests.
Models load on demand. `GET /models` reports their identities and load state.
`/healthz` does not answer while a request is computing.

If the files on disk change and the service has been unused for 30 minutes, it exits
with code 75. Restart it to load the new files.

## Endpoints

| Client settings `endpoint` | Path used by client | Body |
|--------------------------|---------------------|------|
| `http://127.0.0.1:9800/whisper` | `POST …/transcribe` | raw PCM (pcm_s16le), query `sample_rate/channels/encoding/model` |
| `http://127.0.0.1:9800/pose` | `POST …/track` | JSON `{model, frames:[{uri,frame_idx,t_rel}]}` |
| `http://127.0.0.1:9800/hand` | `POST …/track` | same request shape |

- **Whisper response**: `{segments:[{start,end,text}]}` (seconds); empty PCM → empty segments.
- **Pose response**: `{frames:[{frame_idx,t_rel,keypoints:[{name,x,y,confidence}]}]}`; no person → empty `keypoints`.
- **Hand response**: `{frames:[{frame_idx,t_rel,hands:[{side,keypoints:[…]}]}]}`, `side∈{left,right}`.
- **Frame URI**: local path or `file://` on the service host. Unreachable → non-2xx JSON `{error, detail, …}`.
