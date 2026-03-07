import asyncio

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import os

app = FastAPI(title="Drone Control Hub")

# --- 配置 ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 无人机 IP 配置
DRONE_HOST = os.getenv("DRONE_IP", "10.87.49.48")  # 修改为你的无人机IP
DRONE_HTTP_URL = f"http://{DRONE_HOST}:8080"
DRONE_TCP_PORT = 8081

# 共享 HTTP 客户端
client = httpx.AsyncClient(base_url=DRONE_HTTP_URL, timeout=10.0)

print(f"代理配置 -> HTTP: {DRONE_HTTP_URL} | TCP: {DRONE_HOST}:{DRONE_TCP_PORT}")

# --- Pydantic 模型 (用于 POST 请求参数验证) ---
class Waypoint(BaseModel):
    lat: float
    lon: float
    alt: float

class PIDWaypoint(Waypoint):
    yaw: float

class YawControl(BaseModel):
    yaw_angle: float

class AltitudeControl(BaseModel):
    altitude: float

class ZoomControl(BaseModel):
    zoom_ratio: float

# --- HTTP 转发辅助函数 ---
async def forward_request(method: str, path: str, json_data=None, content=None, headers=None):
    try:
        resp = await client.request(method, path, json=json_data, content=content, headers=headers)
        # 尝试返回 JSON，如果失败则返回文本
        if "application/json" in resp.headers.get("content-type", ""):
            return resp.json()
        return resp.text
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"无人机连接失败: {exc}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =================================================================
# 1. TCP 转 WebSocket (Telemetry Stream - Port 8081)
#    前端连接: ws://localhost:8000/ws/telemetry
# =================================================================

@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket):
    """
    建立一个管道：
    Drone TCP (8081) -> Python -> Frontend WebSocket
    """
    await ws.accept()

    reader = None
    writer = None

    try:
        # 1. 连接到无人机的 TCP 端口
        print(f"尝试连接无人机 TCP 流: {DRONE_HOST}:{DRONE_TCP_PORT}...")
        reader, writer = await asyncio.open_connection(DRONE_HOST, DRONE_TCP_PORT)
        print("无人机 TCP 连接成功")

        # 2. 循环读取并转发
        buffer_size = 4096
        while True:
            # 从 TCP 读取数据
            data = await reader.read(buffer_size)
            if not data:
                print("无人机 TCP流已关闭")
                break

            # 转发给前端 WebSocket (原样转发字节流，让前端去解析 JSON)
            # 也可以在这里用 data.decode() 转成文本发送
            await ws.send_bytes(data)

    except WebSocketDisconnect:
        print("前端 WebSocket 断开连接")
    except ConnectionRefusedError:
        print("无法连接到无人机 TCP 端口 (Connection Refused)")
        await ws.close(code=1011, reason="Drone TCP Unreachable")
    except Exception as e:
        print(f"Telemetry Bridge Error: {e}")
        try:
            await ws.close(code=1011)
        except:
            pass
    finally:
        # 清理 TCP 连接
        if writer:
            writer.close()
            await writer.wait_closed()
        print("清理连接完成")


# =================================================================
# 2. Control Endpoints (HTTP POST - Port 8080)
# =================================================================

# --- 无参数命令 ---
@app.post("/send/takeoff")
async def takeoff(): return await forward_request("POST", "/send/takeoff")

@app.post("/send/land")
async def land(): return await forward_request("POST", "/send/land")

@app.post("/send/RTH")
async def rth(): return await forward_request("POST", "/send/RTH")

@app.post("/send/abort/DJIMission")
async def abort_dji(): return await forward_request("POST", "/send/abort/DJIMission")

@app.post("/send/abortMission")
async def abort_virtual(): return await forward_request("POST", "/send/abortMission")

@app.post("/send/enableVirtualStick")
async def enable_stick(): return await forward_request("POST", "/send/enableVirtualStick")

@app.post("/send/camera/startRecording")
async def start_rec(): return await forward_request("POST", "/send/camera/startRecording")

@app.post("/send/camera/stopRecording")
async def stop_rec(): return await forward_request("POST", "/send/camera/stopRecording")

# --- JSON 参数命令 ---
@app.post("/send/gotoWP")
async def goto_wp(p: Waypoint):
    return await forward_request("POST", "/send/gotoWP", json_data=p.dict())

@app.post("/send/gotoWPwithPID")
async def goto_wp_pid(p: PIDWaypoint):
    return await forward_request("POST", "/send/gotoWPwithPID", json_data=p.dict())

@app.post("/send/gotoYaw")
async def goto_yaw(p: YawControl):
    return await forward_request("POST", "/send/gotoYaw", json_data=p.dict())

@app.post("/send/gotoAltitude")
async def goto_alt(p: AltitudeControl):
    return await forward_request("POST", "/send/gotoAltitude", json_data=p.dict())

@app.post("/send/camera/zoom")
async def cam_zoom(p: ZoomControl):
    return await forward_request("POST", "/send/camera/zoom", json_data=p.dict())

# --- 复杂轨迹 (字符串/CSV) ---
# 前端发送格式: lat,lon,alt;lat,lon,alt... (纯文本或 JSON string)
# 这里假设前端直接发 body 过来，或者发 JSON 里的一个字段，这里简化为透传 Body
@app.post("/send/navigateTrajectory")
async def nav_traj(request: Request):
    body = await request.body()
    return await forward_request("POST", "/send/navigateTrajectory", content=body)

@app.post("/send/navigateTrajectoryDJINative")
async def nav_traj_dji(request: Request):
    body = await request.body()
    return await forward_request("POST", "/send/navigateTrajectoryDJINative", content=body)

# --- CSV/Plain Text 命令 (Stick, Gimbal) ---
@app.post("/send/stick")
async def stick_input(request: Request):
    # 强制 Header 为 text/plain
    return await forward_request("POST", "/send/stick", content=await request.body(), headers={"Content-Type": "text/plain"})

@app.post("/send/gimbal/pitch")
async def gimbal_pitch(request: Request):
    return await forward_request("POST", "/send/gimbal/pitch", content=await request.body(), headers={"Content-Type": "text/plain"})

@app.post("/send/gimbal/yaw")
async def gimbal_yaw(request: Request):
    return await forward_request("POST", "/send/gimbal/yaw", content=await request.body(), headers={"Content-Type": "text/plain"})


# =================================================================
# 3. Status Endpoints (HTTP GET - Port 8080)
# =================================================================

@app.get("/status/waypointReached")
async def status_wp_reached(): return await forward_request("GET", "/status/waypointReached")

@app.get("/status/intermediaryWaypointReached")
async def status_int_wp_reached(): return await forward_request("GET", "/status/intermediaryWaypointReached")

@app.get("/status/yawReached")
async def status_yaw_reached(): return await forward_request("GET", "/status/yawReached")

@app.get("/status/altitudeReached")
async def status_alt_reached(): return await forward_request("GET", "/status/altitudeReached")

@app.get("/status/camera/isRecording")
async def status_is_recording(): return await forward_request("GET", "/status/camera/isRecording")


# =================================================================
# 4. Legacy Telemetry Endpoints (HTTP GET - Port 8080)
# =================================================================

@app.get("/Connection")
async def legacy_connection(): return await forward_request("GET", "/Connection")

@app.get("/aircraft/allStates")
async def legacy_all_states(): return await forward_request("GET", "/aircraft/allStates")

@app.get("/aircraft/speed")
async def legacy_speed(): return await forward_request("GET", "/aircraft/speed")

@app.get("/aircraft/heading")
async def legacy_heading(): return await forward_request("GET", "/aircraft/heading")

@app.get("/aircraft/attitude")
async def legacy_attitude(): return await forward_request("GET", "/aircraft/attitude")

@app.get("/aircraft/location")
async def legacy_location(): return await forward_request("GET", "/aircraft/location")

@app.get("/aircraft/gimbalAttitude")
async def legacy_gimbal(): return await forward_request("GET", "/aircraft/gimbalAttitude")

@app.get("/home/location")
async def legacy_home(): return await forward_request("GET", "/home/location")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)