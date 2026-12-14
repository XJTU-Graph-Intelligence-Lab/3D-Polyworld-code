import numpy as np
from collections import defaultdict


def remove_vertices_keep_connections(adj_matrix, vertices_to_remove):
    """
    从多边形连接矩阵中移除指定顶点，保持剩余顶点的连接关系。
    被移除的顶点设为自环（对角线为1）。
    如果某个多边形只剩2个顶点，则将这2个顶点也设为自环。
    
    Parameters:
    -----------
    adj_matrix : np.ndarray, shape (N, N)
        连接矩阵，表示多个多边形的连接关系和自环
    vertices_to_remove : list or np.ndarray
        要移除的顶点索引列表
    
    Returns:
    --------
    new_matrix : np.ndarray
        修改后的连接矩阵
    """
    N = adj_matrix.shape[0]
    new_matrix = adj_matrix.copy()
    vertices_to_remove = set(vertices_to_remove)
    
    # 步骤1: 找出所有多边形（连通分量中的环）
    polygons = find_polygons(new_matrix)
    
    # 步骤2: 处理每个多边形
    for poly in polygons:
        # 计算该多边形中剩余的顶点
        remaining = [v for v in poly if v not in vertices_to_remove]
        removed_in_poly = [v for v in poly if v in vertices_to_remove]
        
        if len(remaining) <= 2:
            # 如果剩余顶点<=2，全部设为自环，清除它们之间的连接
            for v in poly:
                new_matrix[v, :] = 0
                new_matrix[:, v] = 0
                new_matrix[v, v] = 1  # 自环
                
        else:
            # 剩余顶点>2，需要保持连接关系
            
            # 2.1 先处理被移除的顶点：设为自环
            for v in removed_in_poly:
                new_matrix[v, :] = 0
                new_matrix[:, v] = 0
                new_matrix[v, v] = 1  # 自环
            
            # 2.2 在剩余顶点中重建连接关系（保持原有顺序）
            # 获取多边形中顶点的循环顺序
            ordered_vertices = get_polygon_order(new_matrix, poly)
            
            # 过滤掉被移除的顶点，保持相对顺序
            filtered_order = [v for v in ordered_vertices if v not in vertices_to_remove]
            
            # 重建环状连接: A-C-D-A
            n_remain = len(filtered_order)
            for i in range(n_remain):
                u = filtered_order[i]
                v = filtered_order[(i + 1) % n_remain]
                # 确保双向连接
                new_matrix[u, v] = 1
                # new_matrix[v, u] = 1
    
    return new_matrix


def find_polygons(adj_matrix):
    """
    找出所有的多边形（基于邻接矩阵的环检测）
    返回每个多边形包含的顶点列表
    """
    N = adj_matrix.shape[0]
    visited = [False] * N
    polygons = []
    
    for start in range(N):
        if visited[start]:
            continue
            
        # BFS/DFS找连通分量
        component = []
        stack = [start]
        
        while stack:
            u = stack.pop()
            if visited[u]:
                continue
            visited[u] = True
            component.append(u)
            
            # 找邻居（排除自环）
            neighbors = np.where((adj_matrix[u] == 1) & (np.arange(N) != u))[0]
            for v in neighbors:
                if not visited[v]:
                    stack.append(v)
        
        if len(component) >= 3:  # 至少3个点才能形成多边形
            polygons.append(component)
    
    return polygons


def get_polygon_order(adj_matrix, vertices):
    """
    获取多边形顶点的循环顺序（顺时针或逆时针）
    使用DFS找哈密顿路径
    """
    vertices = set(vertices)
    start = min(vertices)  # 从最小的开始
    
    # 构建子图的邻接关系
    order = [start]
    current = start
    remaining = vertices - {start}
    
    while remaining:
        # 找当前点的邻居中在未访问集合里的
        neighbors = np.where((adj_matrix[current] == 1) & 
                           (np.arange(adj_matrix.shape[0]) != current))[0]
        next_vertex = None
        
        for nb in neighbors:
            if nb in remaining:
                next_vertex = nb
                break
        
        if next_vertex is None:
            # 可能不是一个简单环，返回原始顺序
            return list(vertices)
        
        order.append(next_vertex)
        remaining.remove(next_vertex)
        current = next_vertex
    
    return order


# ============== 测试示例 ==============

if __name__ == "__main__":
    # 测试1: 四边形 A-B-C-D-A (0-1-2-3-0)
    print("=" * 50)
    print("测试1: 四边形移除B(顶点1)")
    A = np.zeros((4, 4))
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]  # 四边形
    for u, v in edges:
        A[u, v] = 1
    
    print("原始矩阵:")
    print(A)
    
    # 移除顶点1 (B)
    result = remove_vertices_keep_connections(A, [1])
    print("\n移除顶点1后:")
    print(result)
    print("预期: 0-2-3-0 形成三角形, 顶点1自环")
    
    # 测试2: 剩余2个顶点的情况
    print("\n" + "=" * 50)
    print("测试2: 四边形移除B和C(顶点1,2)，只剩2个顶点")
    result2 = remove_vertices_keep_connections(A, [1, 2])
    print("移除顶点1,2后:")
    print(result2)
    print("预期: 顶点0和3都变为自环，无连接")
    
    # 测试3: 多个多边形
    print("\n" + "=" * 50)
    print("测试3: 两个独立多边形")
    B = np.zeros((6, 6))
    # 多边形1: 0-1-2-0 (三角形)
    edges1 = [(0, 1), (1, 2), (2, 0)]
    # 多边形2: 3-4-5-3 (三角形)
    edges2 = [(3, 4), (4, 5), (5, 3)]
    
    for u, v in edges1 + edges2:
        B[u, v] = 1
    
    print("原始矩阵:")
    print(B)
    
    # 从第一个多边形移除顶点1
    result3 = remove_vertices_keep_connections(B, [1])
    print("\n移除顶点1后:")
    print(result3)
    print("预期: 多边形1变为0-2-0(边), 但2个顶点应全变自环; 多边形2不变")