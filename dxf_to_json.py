import ezdxf
import json
from glob import glob
import os

def dxf_to_json(dxf_path, json_path):
    # DXFファイルを読み込む
    doc = ezdxf.readfile( dxf_path)
    msp = doc.modelspace()

    # データ構造を準備
    data = {
        "lines": [],
        "blocks": []
    }

    # LINEエンティティを抽出
    for line in msp.query("LINE"):
        start = [line.dxf.start.x, line.dxf.start.y]
        end = [line.dxf.end.x, line.dxf.end.y]
        data["lines"].append({"start": start, "end": end})

    # INSERTエンティティ（ブロック参照）を抽出
    for insert in msp.query("INSERT"):
        location = [insert.dxf.insert.x, insert.dxf.insert.y]
        name = insert.dxf.name
        data["blocks"].append({"name": name, "location": location})

    # JSONファイルに保存
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

# 実行例
if __name__ == "__main__":
    #dxf_to_json("K1-K0101_REV9.dxf", "dxf_entities.json")
    files = glob("DXF\\*.dxf")
    for name in files:
        output_jason_name = os.path.basename(name)[3:10] + "_entities.json"
        print(output_jason_name)
        dxf_to_json(name, output_jason_name)
