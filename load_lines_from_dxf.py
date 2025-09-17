'''
以下は、DXFファイル内の矢印（線分）を解析し、全ての終点についての大元の始点群と、
全ての始点についての最終的な終点群を取得し、JSON形式で出力するPythonコードのサンプルです。
補足
dfs() 関数は再帰的に接続をたどり、最終的な端点を収集します。
forward_graph は始点→終点の接続、reverse_graph は終点→始点の接続です。
round(coord, 4) は座標の誤差吸収のために使用しています（必要に応じて調整可能）。
'''

import ezdxf 
from collections import defaultdict 

def load_lines_from_dxf(file_path): 
    doc = ezdxf.readfile(file_path) 
    msp = doc.modelspace() 
    lines = [] 
    for entity in msp.query("LINE"): 
        start = tuple(round(coord, 4) for coord in entity.dxf.start) 
        end = tuple(round(coord, 4) for coord in entity.dxf.end) 
        lines.append((start, end)) 
    return lines 

def build_connection_graph(lines): 
    forward_graph = defaultdict(list) 
    reverse_graph = defaultdict(list) 
    for start, end in lines: 
        forward_graph[start].append(end) 
        reverse_graph[end].append(start) 
    return forward_graph, reverse_graph 
    
def dfs(graph, node, visited): 
    if node in visited: 
        return [] 
    visited.add(node) 
    if node not in graph or not graph[node]: 
        return [node] 
    results = [] 
    for neighbor in graph[node]: 
        results.extend(dfs(graph, neighbor, visited.copy())) 
    return results 

def trace_all_paths(lines): 
    forward_graph, reverse_graph = build_connection_graph(lines) 
    # 終点 → 大元の始点群 
    end_to_roots = {} 
    for end in reverse_graph: 
        visited = set() 
        roots = dfs(reverse_graph, end, visited) 
        end_to_roots[end] = roots 
    # 始点 → 最終的な終点群 
    start_to_leaves = {} 
    for start in forward_graph: 
        visited = set() 
        leaves = dfs(forward_graph, start, visited) 
        start_to_leaves[start] = leaves 
    return { "end_point_to_root_starts": end_to_roots, 
            "start_point_to_final_ends": start_to_leaves } 

def stringify_keys(d):
    return {str(k): v for k, v in d.items()}

def main():
    # 使用例 
    file_path = "DXF\\K1-K0101_REV9_除害HF排水原水槽.dxf" 
    lines = load_lines_from_dxf(file_path) 
    result_json = trace_all_paths(lines) 

    # キーを文字列に変換
    result_json_str_keys = {
        "end_point_to_root_starts": stringify_keys(result_json["end_point_to_root_starts"]),
        "start_point_to_final_ends": stringify_keys(result_json["start_point_to_final_ends"])
    }

    # 結果表示 
    import json 
    print(json.dumps(result_json_str_keys, indent=2))

    with open('load_line_from_dxf.json', 'w', encoding='utf-8') as f:
        json.dump(result_json_str_keys, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
