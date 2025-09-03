'''
# 実装のポイント（何をしたか）
/mnt/data/output.json を読み込み、最初の要素から width=2384.0, height=1684.0 を取得。以降の要素はすべて center=[x,y], radius=r として収集。1
Matplotlib で 1pt=1px 相当（DPI=72） になるように図のサイズを (width/72, height/72) inch に設定。
軸域を [0, width] × [0, height] にし、Y 軸を反転（set_ylim(height, 0)）して画像座標系（左上原点）に合わせる。
patches.Circle で fill=False, edgecolor='red', linewidth=1.0 の円を全件追加。
余白ゼロ（full-bleed）で PDF 保存。
'''
import json
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

# 1) JSON を読む
with open('output.json', 'r') as f:
    data = json.load(f)

# 2) 用紙サイズと円データを抽出
page_info = data[0]
width  = float(page_info['width'])
height = float(page_info['height'])

circles = []
for item in data[1:]:
    c = item.get('center')
    r = item.get('radius')
    if c is None or r is None:
        continue
    circles.append((float(c[0]), float(c[1]), float(r)))

# 3) 図と座標系（左上原点, Y 下向き）
fig = plt.figure(figsize=(width/72.0, height/72.0), dpi=72)
ax = fig.add_axes([0, 0, 1, 1])              # 余白ゼロ
ax.set_xlim(0, width)
ax.set_ylim(height, 0)                        # Y 軸反転
ax.set_aspect('equal', adjustable='box')
ax.axis('off')

# 4) 赤い輪郭・塗りつぶしなしの円を追加
for (cx, cy, r) in circles:
    ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor='red', linewidth=1.0))

# 5) PDF 出力
fig.savefig('output.pdf', format='pdf')
plt.close(fig)
