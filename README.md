# Door Open Monitor (OpenCV)

使用摄像头监测门区域（ROI）是否发生显著变化，触发后执行“切换屏幕”动作。

## 安装

```bash
python3 -m pip install -r requirements.txt
```

## 运行

```bash
python3 door_monitor.py --method frame_diff --threshold 0.12 --min-trigger-frames 3 --cooldown 5
```

启动后会先弹出**动态彩色**画面，鼠标拖拽框选 ROI，按 `Enter/Space` 确认，`c` 清空重选，`q` 取消。  
默认确认后不再显示预览窗口（后台监测），按 `Ctrl+C` 退出。

如果你希望**从启动开始就完全不弹窗口**，可以固定 ROI：

```bash
python3 door_monitor.py --roi 393,525,260,322 --method baseline_diff --threshold 0.03 --rearm-threshold 0.01 --min-trigger-frames 2 --diff-pixel-threshold 15 --switch-cmd 'open -a "PyCharm"'
```

你也可以让程序自动记住 ROI（默认保存在 `.door_roi.json`）：
- 第一次运行会弹一次 ROI 选择框，结束后自动保存
- 之后运行会自动加载 ROI，不再弹框
- 想重新选框：加 `--reselect-roi`

如果你想继续看实时画面：

```bash
python3 door_monitor.py --show-preview
```

## 触发动作（指定屏幕）

默认行为：
- macOS: `Ctrl + Right`（切到右侧桌面）
- Windows: `Win + Ctrl + Right`
- Linux: `Ctrl + Alt + Right`（依赖 `xdotool`）

也可以用 `--switch-cmd` 指定自定义命令：

```bash
python3 door_monitor.py --switch-cmd "osascript -e 'tell application \"System Events\" to key code 123 using control down'"
```

上例表示触发后切到左侧桌面。你可以替换为任何脚本/命令（例如切到特定应用窗口）。

## 常见问题：门开了但没触发

1) 先用调试模式确认“切屏动作”是否可用：

```bash
python3 door_monitor.py --debug
```

运行后按 `t` 手动触发一次切屏。

2) 慢速开门时，`frame_diff` 可能不敏感，建议改为基线差分：

```bash
python3 door_monitor.py --method baseline_diff --threshold 0.03 --rearm-threshold 0.01 --min-trigger-frames 2 --diff-pixel-threshold 15 --debug
```

3) 如果你在 macOS：
- 给终端/IDE 开启“辅助功能”权限（系统设置 -> 隐私与安全性 -> 辅助功能）。
- 确认 Mission Control 里“切换到右侧空间”快捷键是 `Ctrl + Right`。

## 后台运行（终端关闭后继续）

```bash
nohup python3 door_monitor.py --method baseline_diff --threshold 0.03 --rearm-threshold 0.01 --min-trigger-frames 2 --diff-pixel-threshold 15 --switch-cmd 'open -a "PyCharm"' > door_monitor.log 2>&1 &
echo $! > door_monitor.pid
```

停止：

```bash
kill "$(cat door_monitor.pid)"
```
