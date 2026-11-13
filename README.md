# DBD_QTE

Dead by Daylight 自动 QTE 助手（Perfect QTE）。纯屏幕像素识别 + SendInput 发送空格：
不读内存、不注入、不挂钩子、不联网、不需要管理员权限。

> 仅供学习与本地测试。自动输入可能与游戏规则或反作弊机制冲突，账号风险自负。

## 功能

- 修机 / 治疗 / 治疗自己：识别圆形 QTE 与指针，预判并瞄准 GREAT 区间中心
- 上钩挣脱：宽白弧（约 59°）+ 转速约束，识别后瞄准白弧中心
- 被抱起挣扎（Wiggle）：左右双成功区检测，优先 GREAT 实心核心、退化瞄准 GOOD
- 连续 QTE（Merciless Storm 类）快速重武装；黄/红反馈帧绝不追加按键
- 修机 / 治疗绝对优先；无法确定时一律回退 repair 安全路径

## 目录

- `src/qte_clean.py` — 主程序：检测状态机、延迟自适应、托盘、日志
- `src/fast_geo.py` — 极坐标采样、圆环校验、HUD 评分、指针/区段/厚度检测
- `src/wiggle_logic.py` — 抱人挣扎双区瞄准逻辑
- `src/ring_finder.py` — 圆环自动定位
- `src/input_win.py` — SendInput / 前台窗口检查
- `src/tray_win.py` — 系统托盘图标与菜单
- `src/dxgi_capture.py` — DXGI Desktop Duplication 采集后端（v33 起）
- `src/templates/` — HUD 动作标签模板
- `docs/versions/` — v1 → v33 每个版本的说明
- `docs/VERSION_HISTORY.md` — 版本历史一览

## 从源码运行

```powershell
pip install mss opencv-python numpy pillow pystray dxcam comtypes
python src/qte_clean.py
```

默认 `--capture auto`：有 dxcam 时用 DXGI（带真实呈现时间戳），否则回退 mss。
可用 `--capture mss` 强制旧采集后端。

## 打包

`src/DBDQTE.spec` 为 PyInstaller 规格（入口 qte_clean.py）。历史发布包（v2–v33）
未随仓库提交，避免仓库膨胀。

## 版本历史

v1 → v33 每个版本对应一个 commit + 同名 tag，见 [docs/VERSION_HISTORY.md](docs/VERSION_HISTORY.md)。

## 已知限制

- 自动输入存在游戏规则与反作弊风险，无法保证账号安全
- HUD 进度条门槛为固定亮度 150（故意不改，避免非修机画面误武装）
- 动作标签模板基于 4K 中文界面，其他语言安全回退 repair
