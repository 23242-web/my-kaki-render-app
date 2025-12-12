import os
import cv2
import numpy as np
import csv
from ultralytics import YOLO
from flask import Flask, request, jsonify, send_file, render_template
import io

# =========================================================
# 1. 設定: モデル、フォルダ、判定閾値
# =========================================================

# 【重要】best.pt が app.py と同じフォルダ直下にあるため、パスを修正
MODEL_PATH = 'best.pt' 

HARVEST_THRESHOLDS = {
    'OK_ORANGE': 25,    # Hが25未満 (熟) なら収穫OK
    'NG_GREEN': 40      # Hが40以上 (未熟) なら収穫NG
}

# グローバル変数としてYOLOモデルを初期化 (起動時に一度だけロードする)
try:
    GLOBAL_MODEL = YOLO(MODEL_PATH)
    print("✅ YOLO Model loaded successfully.")
except Exception as e:
    print(f"致命的なエラー: モデルのロードに失敗しました。パスを確認してください: {MODEL_PATH}")
    print(f"エラー内容: {e}") 
    GLOBAL_MODEL = None

# =========================================================
# 2. 関数定義 (既存の処理ロジック)
# =========================================================

def get_harvest_label(mean_h):
    """平均H値に基づいて収穫OK/NGを判定するロジック"""
    if mean_h < HARVEST_THRESHOLDS['OK_ORANGE']:
        return "✅ OK (Ripe Orange)", (0, 255, 0) 
    elif mean_h >= HARVEST_THRESHOLDS['NG_GREEN']:
        return "❌ NG (Unripe Green)", (0, 0, 255) 
    else:
        return "⚠️ Check (Yellow)", (0, 255, 255) 

def analyze_and_draw(image, mask_data, original_image, original_filename): 
    """画像から柿を切り抜き、HSV分析を行い、結果を画像に描画する"""
    
    # ... (マスク処理、HSV分析、バウンディングボックス計算のロジックは省略せずに含まれている必要があります) ...

    if len(mask_data) == 0:
        return image, None, "No Kaki Detected", None

    mask = mask_data[0].cpu().numpy() 
    mask_resized = cv2.resize(mask, (original_image.shape[1], original_image.shape[0]), interpolation=cv2.INTER_LINEAR)
    final_mask = (mask_resized > 0.5).astype('uint8') * 255
    
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
    if not contours: return image, None, "Mask Error", None
    x, y, w, h = cv2.boundingRect(contours[0])
    
    hsv_original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2HSV) 
    h_values = hsv_original_image[:, :, 0][final_mask > 0]
    
    if len(h_values) == 0: return image, None, "HSV Analysis Failed", None

    mean_h = int(np.mean(h_values))
    mean_hsv = np.array([mean_h, 0, 0]) # SとVはWeb APIでは利用しないため省略
    
    harvest_label, text_color = get_harvest_label(mean_h)
    text_to_draw = f"{harvest_label} (H={mean_h})"
                
    # --- 柿単体の切り抜き画像を生成 ---
    isolated_kaki = np.zeros_like(original_image, dtype=np.uint8)
    isolated_kaki[final_mask > 0] = original_image[final_mask > 0] 
    cropped_isolated_kaki = isolated_kaki[y:y+h, x:x+w]
    
    # 切り抜き画像にテキストを描画
    font_scale_iso = 0.4 
    thickness_iso = 2
    (text_w_iso, text_h_iso), baseline_iso = cv2.getTextSize(text_to_draw, cv2.FONT_HERSHEY_SIMPLEX, font_scale_iso, thickness_iso)
    
    cv2.rectangle(cropped_isolated_kaki, (0, 0), (text_w_iso + 20, text_h_iso + 18), text_color, -1) 
    cv2.putText(cropped_isolated_kaki, text_to_draw, (10, text_h_iso + 12),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale_iso, (255, 255, 255), thickness_iso)

    return cropped_isolated_kaki, mean_hsv, harvest_label, text_color

# =========================================================
# 3. Flask Web API の実装
# =========================================================

app = Flask(__name__)

# フロントエンド (index.html) を配信するルート
@app.route('/')
def index():
    return render_template('index.html')

# 柿の判定リクエストを受け付ける API エンドポイント
@app.route('/analyze', methods=['POST'])
def analyze_kaki():
    
    if GLOBAL_MODEL is None:
        return jsonify({"error": "AI model failed to load at startup."}), 500

    if 'file' not in request.files:
        return jsonify({"error": "画像ファイルがリクエストに含まれていません。"}), 400
    
    file = request.files['file']
    filename = file.filename
    
    try:
        # 画像ファイルをメモリ上で読み込む
        img_data = file.read()
        np_arr = np.frombuffer(img_data, np.uint8)
        img_original = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            
        # 処理実行
        results = GLOBAL_MODEL(source=img_original, save=False, conf=0.1, iou=0.7, verbose=False) 
        result = results[0] 
        
        if result.masks is None or len(result.masks.data) == 0:
            return jsonify({"status": "failed", "message": "柿が検出されませんでした。"}), 200

        # 柿の切り抜き処理
        cropped_kaki, mean_hsv, harvest_label, text_color = analyze_and_draw(
            img_original.copy(), result.masks.data, img_original, filename
        )
        
        if mean_hsv is None:
            return jsonify({"status": "failed", "message": "HSV分析に失敗しました。"}), 500

        # 切り抜き画像をJPEGバイナリにエンコード
        is_success, buffer = cv2.imencode(".jpg", cropped_kaki)
        
        response = send_file(
            io.BytesIO(buffer),
            mimetype='image/jpeg',
            as_attachment=False # ブラウザに直接表示させる
        )
        
        # 判定結果をカスタムヘッダーとして追加
        response.headers['X-Kaki-H-Value'] = str(mean_hsv[0])
        response.headers['X-Kaki-Label'] = harvest_label
        
        return response

    except Exception as e:
        print(f"Error during analysis: {e}")
        return jsonify({"error": f"サーバー内部エラー: {str(e)}"}), 500


# アプリケーションのエントリーポイント
if __name__ == '__main__':
    # Renderデプロイのため、環境変数 $PORT を使用
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host='0.0.0.0', port=port)