# 코드 분류 / Code Map — `~/drone_active_project` (2026-11-27 재구성 후)

2026-11-27에 역할별 폴더로 재구성했습니다 (파일 이동 + 경로 수정만, 로직·값 변경 없음).
옛 경로 → 새 경로 표는 `docs/PROVENANCE.md` 마지막 절에 있습니다.
비행 확인 버전: T-pose 140°/0.8, forward max 1.5 m/s, yaw max 30 °/s (2026-11-24 GUIDED follow + yaw 비행).

---

## 전체 흐름 (비행 중)

```
IMX500 카메라
  └─ [drone-vision.service]  vision/imx_pose_tracking.py
        감지 → 추적 → 검증 → 포즈 명령 → 타깃 선택 → follow 명령(forward, yaw)
        └─ 기록: track_run/follow_shadow.jsonl   ← 두 프로세스 사이의 유일한 연결
  └─ [drone-bridge.service]  bridge/guided_service.sh → bridge/guided_bridge_uart.py
        jsonl 읽기 → 안전 조건 (ARMED + GUIDED + EKF/GPS + 최신 데이터) → MAVLink 속도/yaw 명령
        └─ UDP 127.0.0.1:14551
  └─ [drone-router.service]  mavlink-routerd (deploy/mavlink-router.conf)
        UART 921600 ↔ STM32 (ArduPilot)   /   UDP 14550 → Mission Planner (Wi-Fi)
```

## 폴더

| 폴더 | 내용 |
|---|---|
| `vision/` | 비전 프로그램 (카메라 → follow 명령) |
| `vision/core/` | 비전·follow 공용 모듈 (예전 `windows_src/`) |
| `bridge/` | GUIDED 브리지 (안전 확인 → 드론 명령) |
| `bridge/mavlink/` | MAVLink 변환·안전 게이트·통신 |
| `deploy/` | 부팅 자동 실행 설정 |
| `tests/vision/`, `tests/bridge/` | 오프라인 테스트 |
| `archive/` | 비행에 안 쓰지만 ECE 57000용으로 보관 (실행·테스트 가능) |
| `docs/` | 문서 |
| `model/`, `track_run/`, `.venv-track/` | 모델, 실행 출력, 파이썬 환경 (루트에 그대로) |

---

## vision/ — drone-vision 서비스
| 파일 | 줄 | 역할 |
|---|---|---|
| `vision/imx_pose_tracking.py` | 478 | **진입점**: IMX500 카메라, 메인 루프, PC 뷰어(TCP 5001), jsonl 기록 |
| `vision/follow_config.py` | 57 | **Pi 비행 파라미터**: 속도·yaw 게인과 상한 |
| `vision/pi_follow_controller.py` | 121 | Pi용 follow 컨트롤러 (발목이 보이는지 체크 추가) |
| `vision/no_person_landing.py` | 69 | `PiTargetSelector` + 10초 no-person LAND 타이머 (비행 시 off) |
| `vision/core/imx500_tracking_pipeline.py` | 295 | 프레임 1장 처리: 아래 모듈들을 순서대로 조립 |
| `vision/core/pose_detections.py` | 79 | IMX500 출력 → 사람 박스 + 17개 키포인트 |
| `vision/core/person_tracker.py` | 67 | BoT-SORT 추적 (track ID 부여) |
| `vision/core/keypoint_track_association.py` | 54 | track 박스 ↔ 포즈 키포인트 매칭 |
| `vision/core/geometry_utils.py` | 41 | 박스 변환, IoU |
| `vision/core/track_validator.py` | 238 | CANDIDATE → CONFIRMED → LOST 상태 |
| `vision/core/coco_keypoints.py` | 75 | 키포인트 번호 상수 |
| `vision/core/coco_pose_recognizer.py` | 210 | 포즈 판별: 한 팔 들기 / T-pose / 더블 바이셉스 |
| `vision/core/pose_command_stabilizer.py` | 181 | 포즈 명령 흔들림 방지 (일정 시간 유지돼야 명령) |
| `vision/core/target_selector.py` | 137 | 타깃 선택/해제 상태머신 |
| `vision/core/follow_controller.py` | 475 | **forward/yaw 계산 핵심**: 박스 높이 → 전진 속도, 화면 중심 오차 → yaw |
| `vision/core/follow_shadow.py` | 296 | follow 실행 + jsonl 기록 (`JsonlWriter`, `ShadowFollower`) |
| `vision/core/imx500_follow_adapter.py`, `follow_record.py` | 45, 42 | 파이프라인 결과 → follow 입력, jsonl 레코드 변환 |
| `vision/core/imx500_tracking_overlay.py` | 135 | 뷰어 화면 그리기 |
| `vision/core/diagnostics/follow_shadow_replay.py` | 183 | 기록 재생 진단 도구 (비행에 안 씀) |

## bridge/ — drone-bridge 서비스
| 파일 | 줄 | 역할 |
|---|---|---|
| `bridge/guided_bridge_uart.py` | 180 | **진입점** (`--via-router --live`) |
| `bridge/guided_supervisor.py` | 379 | **핵심**: 언제 보내고 언제 멈추나 (ACTIVE/STOPPING, LAND 처리) |
| `bridge/flight_tx_lock.py` | 219 | FC로 나가는 메시지 최종 검사 (허용 목록 + **세 번째 상한** 1.5 m/s / 30 °/s) |
| `bridge/fc_telemetry.py`, `stream_request.py`, `live_view.py` | 145, 94, 118 | FC 상태 수신, 메시지 주기 요청, `~/guided_live` 표 |
| `bridge/guided_bridge_sim.py`, `sim_transport.py` | 183, 59 | SITL용이지만 진입점이 `Tail`(jsonl 따라 읽기)을 여기서 가져옴 |
| `bridge/guided_service.sh`, `guided_live.sh` | 11, 20 | 서비스 실행, `~/guided_live` |
| `bridge/mavlink/shadow_bridge.py` | 116 | `command_from_record`: jsonl 한 줄 → 명령 |
| `bridge/mavlink/mavlink_adapter.py` | 189 | 명령 → MAVLink 메시지 |
| `bridge/mavlink/safety_gate.py` | 144 | 보낼지 / 0 속도 / 정지 판단 |
| `bridge/mavlink/command_mapper.py` | 56 | SET_POSITION_TARGET 속도·yaw 변환 + **두 번째 상한** |
| `bridge/mavlink/vehicle_state.py` | 76 | HEARTBEAT 등 → 기체 상태 (ARMED, 모드) |
| `bridge/mavlink/uplink_filter.py` | 126 | FC로 가는 메시지 필터 |
| `bridge/mavlink/udp_transport.py`, `serial_transport.py`, `transport.py`, `uart_reconnect.py` | 68, 91, 45, 93 | 통신 (비행 시 router 경유 UDP) |

> 속도 상한이 **세 곳**에 있음: `vision/follow_config.py` (계산) → `bridge/mavlink/command_mapper.py` (변환) →
> `bridge/flight_tx_lock.py` (송신 직전). 값을 바꿀 때는 세 곳 + 테스트를 함께 바꿔야 함 (커밋 `644e723` 참고).

## deploy/
`drone-router.service` + `mavlink-router.conf` (UART → UDP 14550 / 14551), `drone-vision.service`, `drone-bridge.service`,
`install_services.sh` (`sudo deploy/install_services.sh`로 다시 설치), `README.md`

## tests/ — 오프라인 테스트 (각 모듈의 "사용 예시"로 읽기 좋음)
- `tests/vision/`: `test_pi_follow.py`, `test_no_person_landing.py`, `test_onboard_selection.py`(스크립트), `vision/core` 모듈 테스트 12개
- `tests/bridge/`: `test_mavlink_adapter.py`, `test_serial_transport.py`, `test_udp_transport.py`, `test_shadow_bridge.py`, `test_guided_bridge.py`
- `tests/fixtures/live17c_20261027_175344/`: 10-27 실제 세션 기록 (읽는 테스트 없음)
- 실행 방법: `README.md` → *Offline tests* (2026-11-27: 434개 OK + onboard_select 통과)

## archive/ — 비행에 안 씀, ECE 57000용 보관 (실행·테스트 가능)
| 폴더/파일 | 설명 |
|---|---|
| `archive/demo_followme/` | CDR 데모용 SITL LAND 브리지 + `cdr/*.sh` (테스트 `test_land_request.py`) |
| `archive/uart_shadow/` | 송신 없는 UART shadow 단계 (예전 step14b, 테스트 `test_uart_shadow.py`) |
| `archive/shadow_tools/` | replay/live shadow 브리지 |
| `archive/sitl/sitl_scenarios.py` | SITL 시나리오 |
| `archive/imx_pose_smoketest.py` | 카메라·모델 단독 점검 |
| `archive/calibration/` | 10-18 거리 캘리브레이션 기록 |

---

## 추천 분석 순서
1. **두 프로세스 사이 데이터**: `follow_shadow.jsonl` 한 줄 형식 — `vision/imx_pose_tracking.py`(기록) ↔ `bridge/mavlink/shadow_bridge.py` `command_from_record`(읽기)
2. **follow 수식** (비행에서 확인한 부분): `vision/follow_config.py` → `vision/core/follow_controller.py` → `vision/pi_follow_controller.py`
3. **비전 파이프라인**: `vision/core/imx500_tracking_pipeline.py`에서 시작해 vision 표 순서대로
4. **브리지 판단**: `bridge/guided_supervisor.py`
5. **MAVLink 출력**: `bridge/mavlink/mavlink_adapter.py` → `safety_gate.py` → `command_mapper.py` → `bridge/flight_tx_lock.py`
