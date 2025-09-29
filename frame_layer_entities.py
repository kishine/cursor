import ezdxf
import json
from matplotlib import pyplot as plt

def draw_entities(frame_entities, png_file):
    plt.figure(figsize=(9,6))
    for etts in frame_entities:
        if "points" in etts.keys():
            x = [p[0] for p in etts["points"]]
            y = [p[1] for p in etts["points"]]
            if etts["type"] in "LWPOLYLINE":
                plt.plot(x, y, color="green")
            if etts["type"] in "INSERT":
                plt.plot(x, y, color="red", linewidth=0.5)
    plt.savefig(png_file)
    plt.close()

def func01(input_file, output_file):
    # ファイルを読み込む（拡張子が .dxf である必要があります）
    doc = ezdxf.readfile(input_file)

    # モデル空間を取得
    msp = doc.modelspace()

    # Frameレイヤーのエンティティを抽出
    frame_entities = []
    layers = []
    dxf_types = []
    insert_names = []
    for entity in msp:
        if entity.dxftype() not in dxf_types:
            #print(f"type: {entity.dxftype()}")
            dxf_types.append(entity.dxftype())

        if entity.dxf.layer in ["Graph", "主配管", "副配管", "ユーティリティー", "その他"]:
            info = {
                "type": entity.dxftype(),
                "layer": entity.dxf.layer
            }
            # エンティティの種類に応じて属性を追加
            if entity.dxf.layer not in layers:
                print(f"layer: {entity.dxf.layer}")  # 追加: 各エンティティのレイヤー名を出力
                layers.append(entity.dxf.layer)

            # ... existing code ...
            if entity.dxftype() == "INSERT":
                info["name"] = entity.dxf.name
                if info["name"] not in insert_names:
                    #for etty in doc.blocks[info["name"]]:
                    #    for point in etty:
                    #        print(point)
                    insert_names.append(info["name"])
                if info["name"] in "ARROW_1":
                    info["insert"] = list(entity.dxf.insert)      # Vec3をリストに変換
                    x0, y0, _ = info["insert"]
                    l6 = 6
                    if (entity.dxf.xscale < 0) or (entity.dxf.yscale < 0): 
                        l6 = -l6
                    info["rotation"] = entity.dxf.rotation
                    if info["rotation"] == 0.0:
                        info["points"] = [[x0 -l6, y0 -1.5], [x0, y0], [x0 -l6, y0 +1.5]]
                    elif info["rotation"] == 90.0:
                        info["points"] = [[x0 +1.5, y0 -l6], [x0, y0], [x0 -1.5, y0 -l6]]
                    elif info["rotation"] == 180.0:
                        info["points"] = [[x0 +l6, y0 -1.5], [x0, y0], [x0 +l6, y0 +1.5]]
                    elif info["rotation"] == 270.0:
                        info["points"] = [[x0 +1.5, y0 +l6], [x0, y0], [x0 -1.5, y0 +l6]]

            if entity.dxftype() == "LINE":
                info["start"] = list(entity.dxf.start)  # Vec3をリストに変換
                info["end"] = list(entity.dxf.end)      # Vec3をリストに変換
            elif entity.dxftype() == "CIRCLE":
                info["center"] = list(entity.dxf.center)  # Vec3をリストに変換
                info["radius"] = entity.dxf.radius
            elif entity.dxftype() == "LWPOLYLINE":
                pnts = list(entity.get_points())
                pnt = []
                for p in pnts:
                    pnt.append(p[:2])
                info["points"] = pnt

            frame_entities.append(info)

    # 並び替えたいキーの順番を指定
    key_order = ["LWPOLYLINE", "LINE", "INSERT"]
    # 新しい辞書を順番通りに作成
    sorted_dict = [item for value in key_order for item in frame_entities if item["type"] == value]


    draw_entities(sorted_dict, output_file[:-4]+"png")

    # JSONファイルに保存
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sorted_dict, f, ensure_ascii=False, indent=2)

    print("Frameレイヤーのエンティティ情報を抽出しました。")


if __name__ == "__main__":
    from glob import glob
    import os

    files = glob("DXF\\*.dxf")
    for name in files:
        output_jason_name = os.path.basename(name)[3:10] + "_entities.json"
        print(output_jason_name)
        func01(name, output_jason_name)
