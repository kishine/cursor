import openai
from PIL import Image
import base64
import io
import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI APIキーを設定
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    print("OPENAI APIキーが環境変数に設定されていません。")
client = openai.OpenAI(api_key=api_key)

# 画像をbase64に変換
def encode_image(image_path):
    with Image.open(image_path) as img:
        buffered = io.BytesIO()
        img.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode()

# 画像ファイルのパス
image_path = r"debug_v7\04\desc\_roi_bin_ADAPTIVE.png"
base64_image = encode_image(image_path)


# GPT-4 Vision API呼び出し（新形式）
response = client.chat.completions.create(
    model="o4-mini",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "この画像から読み取れるテキストを抽出してください。"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
            ]
        }
    ],
    max_tokens=1000
)

# 結果表示
print(response.choices[0].message.content)
