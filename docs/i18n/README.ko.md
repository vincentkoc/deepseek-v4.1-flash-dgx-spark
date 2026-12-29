![손바닥에 담긴 작은 바다에 햇살이 어른거리고 대왕고래 두 마리가 헤엄치는 모습](../pocket-ocean.jpg)

# DeepSeek V4.1 Flash 1214 · 2× DGX Spark

128 GB Spark 두 대를 ConnectX 케이블 하나로 연결해 단일 OpenAI 호환 엔드포인트에서 DeepSeek를 제공합니다.

[![Python 3.11+](../badges/python.svg)](../setup.md#before-the-first-run) [![라이선스: Apache 2.0](../badges/license.svg)](../../LICENSE) [![GitHub에서 후원하기](../badges/sponsor.svg)](https://github.com/sponsors/vincentkoc)

[English](../../README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · **한국어** · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md) · [Русский](README.ru.md)

TensorFold가 모델을 두 GPU에 나누어 배치합니다. 각 Spark는 자체 NVMe 드라이브에서 Engram 테이블의 절반씩을 읽습니다. 텍스트 생성과 도구 호출은 각각 131,072개 토큰을 담을 수 있는 슬롯 두 개를 공유합니다. 이미지 입력과 세션 저장은 비활성화되어 있습니다.

[Mia의 Spark 두 대 구성법](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d447827b390a0c5e188dbb744d1b74265940/README.md)을 바탕으로 한 이 버전에서는 단일 RoCE 레일, **2.92 bpw EXL3** 체크포인트, 전체 전문가 라우팅, DSpark를 사용합니다.

## 빠른 시작

- [Spark 두 대를 설정하고 직접 연결합니다](../setup.md). 컨트롤러로는 Python 3.11+가 설치되어 있고 두 Spark에 접속할 SSH 키가 준비된 Mac이나 Linux 컴퓨터를 사용하세요.
- 첫 빌드에 필요한 여유 디스크 공간은 **리더에 900 GiB**, **팔로워에 650 GiB**입니다.
- 두 GPU가 모두 유휴 상태여야 합니다. 각 Spark에는 최소 110 GiB의 가용 메모리가 필요합니다.

컨트롤러의 저장소 루트에서 예제 파일을 한 번만 복사하세요.

```sh
cp scripts/local.example.toml local.toml
```

`local.toml`에서 `leader`와 `follower`를 각 Spark의 SSH 별칭으로 설정하세요. 각 별칭은 해당 Spark의 짧은 호스트 이름과 일치해야 합니다. 가중치를 다운로드하기 전에 두 대의 구성을 확인하세요.

```sh
./prepare.sh --check
```

검사를 통과하면 두 Spark를 준비하고 서버를 시작하세요. 리더가 가중치를 다운로드하고 엔진을 빌드한 다음 케이블을 통해 모델을 팔로워로 전송합니다.

```sh
./prepare.sh
./start.sh
```

저희가 사용한 두 Spark에서는 첫 로딩에 약 9½분이 걸렸습니다. 컨트롤러는 팔로워를 먼저 시작하고 두 랭크에서 RoCE를 확인합니다. 그런 다음 Engram 테이블을 열기 위해 모델에 17 + 25의 답을 묻고, 두 랭크 모두 로컬 드라이브에서 데이터를 읽는지 확인합니다.

`Ready. The leader serves http://127.0.0.1:8888/v1` 메시지가 나타날 때까지 기다리세요. 서버를 중지하거나 시스템을 재부팅한 뒤에는 같은 체크아웃 디렉터리에서 `./start.sh`만 실행하면 됩니다.

긴 프롬프트를 사용한다면 준비 단계에서 `./prepare.sh --prefill-4k`를 실행하세요. 32K 토큰 입력에서 [4K 프리필](../tuning.md#long-prompts)을 사용하니 첫 텍스트가 나올 때까지 걸린 시간의 중앙값이 **12.64%** 줄었습니다.

## 요청 보내기

리더에서 다음 명령을 실행하거나, [포트 포워딩을 설정한 뒤](../setup.md#remote-clients) 컨트롤러에서 실행하세요.

```sh
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Write a Python function to reverse a list."}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

응답의 `choices[0].message.content`에서 Python 함수를 확인하세요.

## 자주 쓰는 명령어

| 명령어 | 설명 |
| --- | --- |
| `./start.sh status` | 두 랭크와 리더의 API 상태를 확인합니다. |
| `./start.sh bench` | 두 Spark가 유휴 상태일 때 32K 문맥에서 정보 검색을 테스트합니다. 정답 여부, 첫 텍스트가 나올 때까지 걸린 시간, 프리필 속도, 총 소요 시간을 표시합니다. |
| `./stop.sh` | 두 Spark가 유휴 상태일 때 리더부터 차례로 중지합니다. |
| `./start.sh` | 중지 또는 재부팅 후 다시 시작합니다. |
| `./start.sh restart` | 어느 호스트도 재부팅하지 않고 두 랭크를 다시 시작합니다. |

## 실측 성능

[프리필을 2K에서 4K로 변경](../../README.md#measured-performance)하자 32K 토큰 입력에서 첫 텍스트가 도착하기까지 걸린 시간의 중앙값이 12.962초에서 **11.324초**로 줄었습니다. 200 Gb/s 링크 하나로 각 조건을 6회씩 측정한 결과, 4K에서 산문 생성 속도의 중앙값은 클라이언트 한 대에서 **55.1 토큰/초**, 두 대에서 **합계 85.8 토큰/초**였습니다.

별도 테스트에서는 모델이 122,923개 토큰으로 이루어진 입력에서 12자 코드를 정확히 찾아냈습니다.

이 하드웨어 테스트에는 저희 환경 전용 실행기를 사용했습니다. 여러 환경에서 실행할 수 있는 범용 스크립트는 동일한 모델과 엔진 입력값을 사용하며 표준 OpenSSH로 연결합니다. 범용 컨트롤러는 별도로 테스트했습니다.

[결과와 한계](../results.md) · [문제 해결](../setup.md#troubleshooting) · [업스트림 코드와 튜닝](../tuning.md)

## 기여한 프로젝트와 개발자

[MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)이 설정과
[EXL3 패키지](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635),
패치를 제공합니다. [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)는
Engram을 제공합니다. 런타임은 [TensorFold](https://github.com/ashhart/TensorFold),
[jayleaton의 Spark 관련 작업](https://github.com/jayleaton/deepseek-v41-tensorfold-spark),
[NVIDIA NCCL](https://github.com/NVIDIA/nccl)을 결합한 것입니다. [NOTICE](../../NOTICE)와 [LICENSE](../../LICENSE)를 참고하세요.
