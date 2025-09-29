import json

input_file = "K0105-3_entities.json"
output_file = "K0105-3_insert_only.json"

# メモリ節約のため、1行ずつ読み込む
with open(input_file, "r", encoding="utf-8") as f:
    raw = f.read()

# JSON配列として読み込む
data = json.loads(raw)

# INSERTオブジェクトだけ抽出
insert_objects = [obj for obj in data if obj.get("type") == "INSERT"]

# 新しいファイルに保存
with open(output_file, "w", encoding="utf-8") as f_out:
    json.dump(insert_objects, f_out, ensure_ascii=False, indent=2)

print(f"{len(insert_objects)} 件の INSERT オブジェクトを抽出しました。")
