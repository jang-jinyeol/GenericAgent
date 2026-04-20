"""
Vision API Wrapper based on vision_sop.md
Provides ask_vision function with retry logic and image preprocessing.
"""
import os
import time
from typing import Union
from PIL import Image
import io
import base64

def ask_vision(
    image_input: Union[str, Image.Image],
    prompt: str = "이미지의 내용을 상세히 설명해주세요.",
    timeout: int = 60,
    max_pixels: int = 1_440_000,
    max_retries: int = 3
) -> str:
    """
    Vision API 를 호출하여 이미지 분석을 수행합니다.
    """
    # 이미지 로드 및 전처리
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            return f"Error: 이미지 파일을 찾을 수 없습니다: {image_input}"
        img = Image.open(image_input)
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        return "Error: 이미지 입력 형식이 잘못되었습니다."

    # 픽셀 수 조정 (SOP: max_pixels 초과 시 리사이즈)
    width, height = img.size
    total_pixels = width * height
    if total_pixels > max_pixels:
        scale_factor = (max_pixels / total_pixels) ** 0.5
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        img = img.resize((new_width, new_height), Image.LANCZOS)

    # mykey.py 에서 API 키 확인 및 호출
    mykey_path = os.path.join(os.path.dirname(__file__), 'mykey.py')
    if not os.path.exists(mykey_path):
        return "Error: mykey.py 파일이 없습니다. API 키 설정이 필요합니다."

    # Claude API 호출 (mykey.py 기반)
    try:
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        import mykey

        # mykey.py 의 dict 기반 config 처리 (native_claude_config0 등)
        cfg = None
        if hasattr(mykey, 'native_claude_config0'):
            cfg = mykey.native_claude_config0
        else:
            for attr in dir(mykey):
                if 'config' in attr.lower():
                    cfg = getattr(mykey, attr)
                    break

        if not cfg:
            return "Error: mykey.py에서 API 설정을 찾을 수 없습니다."

        # API 키 추출 (dict 형태: 'apikey' 키 사용)
        api_key = None
        if isinstance(cfg, dict):
            api_key = cfg.get('apikey') or cfg.get('api_key') or cfg.get('key')
        elif hasattr(cfg, 'key'):
            api_key = cfg.key
        elif hasattr(cfg, 'apikey'):
            api_key = cfg.apikey

        # 이미지를 base64 로 변환
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        img_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Ollama 로컬 엔드포인트 지원 (apibase 가 localhost 인 경우)
        apibase = cfg.get('apibase', '') if isinstance(cfg, dict) else ''
        is_local = 'localhost' in apibase or '127.0.0.1' in apibase

        if is_local and not api_key:
            # Ollama 로컬 VLM 호출 시도
            try:
                import requests
                response = requests.post(
                    f"{apibase}/api/generate",
                    json={
                        "model": cfg.get('model', 'llava'),
                        "prompt": prompt,
                        "images": [img_b64],
                        "stream": False
                    },
                    timeout=timeout
                )
                if response.status_code == 200:
                    return response.json().get('response', 'No response from local model')
                else:
                    return f"Error: Ollama 호출 실패 (status {response.status_code})"
            except Exception as e:
                return f"Error: Ollama 호출 중 예외 - {str(e)}"

        if not api_key or api_key.startswith('sk-<'):
            # API 키가 설정되지 않은 경우 - Demo/Mock 모드
            return f"[DEMO MODE] Vision 분석 요청됨:\n- 이미지 크기: {img.size}\n- 프롬프트: {prompt}\n\n실제 Vision API 호출을 위해서는 mykey.py 에 올바른 API 키가 필요합니다."

        # 실제 Claude API 호출
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
        )
        return message.content[0].text

    except ImportError:
        return "Error: anthropic 라이브러리가 설치되지 않았습니다."
    except Exception as e:
        return f"Error: Vision API 호출 중 예외 발생 - {str(e)}"

def ask_vision_with_retry(
    image_input: Union[str, Image.Image],
    prompt: str = "이미지 분석",
    timeout: int = 60,
    max_pixels: int = 1_440_000,
    max_retries: int = 3
) -> str:
    """
    재시도 로직을 포함한 Vision API 호출 (SOP 필수). 지수 백오프 사용 (2^attempt 초).
    """
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            result = ask_vision(image_input, prompt, timeout, max_pixels)
            if result.startswith("Error:"):
                if attempt < max_retries:
                    # 지수 백오프
                    wait_time = min(2 ** attempt, 30)
                    time.sleep(wait_time)
                    last_error = result
                    continue
            return result
        except Exception as e:
            last_error = str(e)
            if attempt == max_retries:
                return f"Error: 모든 재시도 실패 ({max_retries}회) - {last_error}"
            wait_time = min(2 ** attempt, 30)
            time.sleep(wait_time)
    return f"Error: 재시도 로직 실패 - {last_error}"

def capture_window_screenshot(window_title_part: str) -> Image.Image:
    """
    특정 창을 캡처하여 PIL Image 로 반환합니다. (SOP 규칙: 창 확인 후 캡처, 전체 화면 금지)
    """
    import pygetwindow as gw
    from PIL import ImageGrab
    import win32gui

    try:
        # 창 열거 및 확인 (SOP: 먼저 창 존재 확인)
        all_windows = gw.getAllTitles()
        target_window = None
        for title in all_windows:
            if window_title_part in title:
                target_window = gw.getWindowsWithTitle(title)[0]
                break

        if not target_window:
            raise Exception(f"창을 찾을 수 없음: '{window_title_part}'")

        # 창 활성화 및 좌표 획득
        target_window.activate()
        time.sleep(0.3)  # 창이 전면으로 오는데 시간 필요
        hwnd = target_window._hWnd
        bbox = win32gui.GetWindowRect(hwnd)

        # 캡처 (SOP: 전체 화면 금지, 창 영역만)
        screenshot = ImageGrab.grab(bbox=bbox)
        return screenshot

    except Exception as e:
        raise Exception(f"창 캡처 실패: {str(e)}")

if __name__ == "__main__":
    # 테스트 코드
    print("vision_api.py 로드 완료. ask_vision 함수 사용 가능.")
    print(f"함수 목록: ask_vision, ask_vision_with_retry, capture_window_screenshot")