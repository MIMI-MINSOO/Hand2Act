# 검증된 제출 ZIP

[전체 제출 파일 다운로드](Hand2Act_submission_20261204_225529.zip) · [SHA-256](Hand2Act_submission_20261204_225529.zip.sha256)

- 82.77 MiB. `903fa54`의 실제 PiPER 제어 소스에 제출용 실행기/문서를 추가한 검증본입니다.
- 압축 내부 `MANIFEST.json`에 기반 commit 및 실제 포함 파일의 SHA-256이 있습니다.
- 기본 실행은 저장된 MuJoCo 동작 재생. `--mode track`은 RGB 재추적, `--mode robot-dry`는 하드웨어 없는 브리지 검증입니다.
- 실제 PiPER 코드·설정·Linux 실행 안내도 포함합니다. 이번 제출 검증에서 실제 로봇은 움직이지 않았습니다.
- 검증: 압축을 푼 새 환경에서 164 passed / 17 skipped. PiPER dry 120프레임, 양팔 각각 IK 106/106, 전송 0회.

압축을 푼 폴더에서 시작합니다:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-tracking.txt
.venv/bin/python run_submission.py --mode robot-dry --headless
```

Windows는 `.venv\Scripts\python`을 사용합니다. macOS GUI는 `mjpython`을 사용합니다.
전체 단계: [제출 안내](../README_FULL.md). 실제 Linux CAN/로봇 실행은 별도 장비 검증이 필요합니다.

원본 저장소에서 ZIP 재생성: `.venv/bin/python scripts/build_submission.py`.
새 빌드는 `dist/`에 생성되고, 이 검증본은 덮어쓰지 않습니다.
