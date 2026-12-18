"""Interpret a small numeric subset of Python into waypoints. Never execute source."""

import ast
import operator

from .motion import validate

PROMPT = """编程模式。你可以先试算候选点，然后自己编写程序。每轮只选一个操作：
动作 check 加一组 JSON 目标点，按当前场景的能力预检，不执行。
动作 plan 后换行写程序，平台将预览目标点并试算，机械臂不动。下一轮核对后写 动作 run 才执行该程序。也可重新 plan。只有紧接通过预检的下一轮能 run，收到用户新提示后须重写。
动作 stop 结束。
仅支持 Python 数值子集。left、right 是只读实测列表，不能给列表或其元素赋值。可用索引、数值赋值、+ - * / 和 for i in range(n)。每条调用写 left= 和/或 right=，双臂同步。step 是七项绝对值列表，None 保持。shift 是世界系增量 [dx,dy,dz] 毫米，rotate 是绕世界 XYZ 依次旋转的增量角列表，grip 是绝对开度数值。增量从上一目标累计。最多 8 个点。禁止 import，不写 Markdown。每轮只写一个动作，plan 和 run 必须分开两轮。语法示例，数字仅演示计算：
动作 plan
shift(left=[0,0,2])
grip(left=20,right=30)"""

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def compile_steps(source, arms, opening, readings=None):
    """Only scalar arithmetic and bounded loops can emit step() calls."""
    if len(source) > 2500:
        raise ValueError("程序过长，请拆分为多轮")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("程序语法错误，请检查括号或缩进") from exc
    if sum(1 for _ in ast.walk(tree)) > 400:
        raise ValueError("程序过长，请拆分为多轮")
    sensors = {**(readings or {}), **arms}
    values = {}
    rows = []
    cursor = {name: list(pose) for name, pose in arms.items()}

    def number(node):
        match node:
            case ast.Constant(value=x) if type(x) in (int, float):
                v = x
            case ast.Name(id=name) if name in values:
                v = values[name]
            case ast.Subscript(value=ast.Name(id=name), slice=index) if name in sensors:
                i = number(index)
                if type(i) is not int or not 0 <= i < 7:
                    raise ValueError("位姿索引只能是 0 至 6")
                v = sensors[name][i]
                if v is None:
                    raise ValueError(f"{name}[{i}] 在当前位置没有有效标定值")
            case ast.UnaryOp(op=ast.USub(), operand=x):
                v = -number(x)
            case ast.BinOp(left=x, op=op, right=y) if type(op) in _OPS:
                try:
                    v = _OPS[type(op)](number(x), number(y))
                except ZeroDivisionError:
                    raise ValueError("不能除以零") from None
            case _:
                raise ValueError(f"第 {node.lineno} 行需要数值、变量或位姿索引")
        if not -100000 <= v <= 100000:
            raise ValueError("计算结果超出范围")
        return v

    def variable(name, value):
        if name in sensors or name in ("step", "range", "shift", "rotate", "grip"):
            raise ValueError("不能覆盖手臂或函数名")
        values[name] = value

    def target(name, node, pose):
        if name == "grip":
            return [None] * 6 + [number(node)]
        if not isinstance(node, ast.List):
            raise ValueError(f"{name} 需要列表")  # noqa: TRY004 - protocol validation
        if name == "step":
            return [
                None if isinstance(v, ast.Constant) and v.value is None else number(v)
                for v in node.elts
            ]
        if len(node.elts) != 3:
            raise ValueError(f"{name} 需要三个轴的增量")
        delta = [number(v) for v in node.elts]
        if name == "shift":
            return [a + b if b else None for a, b in zip(pose, delta)] + [None] * 4
        from scipy.spatial.transform import Rotation

        start = Rotation.from_euler("xyz", pose[3:6], degrees=True)
        rotation = Rotation.from_euler("xyz", delta, degrees=True) * start
        return [None] * 3 + rotation.as_euler("xyz", degrees=True).tolist() + [None]

    def block(statements, in_loop=False):
        for stmt in statements:
            match stmt:
                case ast.Assign(targets=[ast.Subscript()]):
                    raise ValueError(
                        "实测列表只读，请用 step、shift、rotate 或 grip 生成目标"
                    )
                case ast.Assign(targets=[ast.Name(id=name)], value=expr):
                    variable(name, number(expr))
                case ast.For(
                    target=ast.Name(id=name),
                    iter=ast.Call(func=ast.Name(id="range"), args=[count], keywords=[]),
                    orelse=[],
                ) if not in_loop:
                    n = number(count)
                    if type(n) is not int or not 1 <= n <= 8:
                        raise ValueError("循环次数须为 1 至 8 的整数")
                    for i in range(n):
                        variable(name, i)
                        block(stmt.body, True)
                case ast.Expr(
                    value=ast.Call(func=ast.Name(id=fn), args=[], keywords=kwargs)
                ) if fn in ("step", "grip", "rotate", "shift"):
                    row = {}
                    for arg in kwargs:
                        if arg.arg not in arms or arg.arg in row:
                            raise ValueError(f"第 {stmt.lineno} 行手臂名称重复或无效")
                        row[arg.arg] = target(fn, arg.value, cursor[arg.arg])
                    validate([row], arms, opening)
                    for side, pose in row.items():
                        for axis, x in enumerate(pose):
                            if x is not None:
                                cursor[side][axis] = x
                    rows.append(row)
                    if len(rows) > 8:
                        raise ValueError("程序展开后最多 8 个目标点")
                case _:
                    raise ValueError(
                        f"第 {stmt.lineno} 行仅允许数值赋值、单层 range 循环和动作函数"
                    )

    block(tree.body)
    return validate(rows, arms, opening)
