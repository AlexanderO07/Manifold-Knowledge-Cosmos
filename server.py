"""
Simple Cosmos Server
Run this from the directory containing your galaxy.json file. 
Data center: [-0.0000020061506840743515 -0.0000034242877246517884 0.000004611538502534753]
"""

from flask import Flask, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os
import json

app = Flask(__name__)
CORS(app)

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.route('/')
def index():
    """Serve the embedded viewer"""
    return VIEWER_HTML

@app.route('/galaxy.json')
@app.route('/api/galaxy')  # Support both endpoints
def galaxy_json():
    """Serve galaxy.json from multiple possible locations"""
    possible_paths = [
        os.path.join(BASE_DIR, 'galaxy.json'),
        os.path.join(BASE_DIR, 'public', 'galaxy.json'),
        os.path.join(BASE_DIR, 'data', 'galaxy.json'),
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"Serving galaxy.json from: {path}")
            return send_file(path, mimetype='application/json')
    
    # If no file found, return embedded sample data
    print("No galaxy.json found, using embedded sample data")
    return jsonify(SAMPLE_DATA)

@app.route('/<path:filename>')
def serve_static(filename):
    """Serve any static files"""
    # Try multiple locations
    for folder in [BASE_DIR, os.path.join(BASE_DIR, 'public')]:
        filepath = os.path.join(folder, filename)
        if os.path.exists(filepath):
            return send_file(filepath)
    return "File not found", 404

# Embedded sample data (fallback)
SAMPLE_DATA = [
    {"title":"Artificial intelligence","x":-398.92,"y":79.82,"z":1471.25,"cluster":4},
    {"title":"15.ai","x":-369.01,"y":130.70,"z":1426.67,"cluster":4},
    {"title":"2001: A Space Odyssey","x":-315.46,"y":21.95,"z":1390.73,"cluster":2},
    {"title":"2001: A Space Odyssey (novel)","x":-330.17,"y":13.67,"z":1338.15,"cluster":2},
    {"title":"2024 Indian general election","x":-439.87,"y":106.50,"z":1254.47,"cluster":1},
    {"title":"3D optical data storage","x":-407.45,"y":-52.15,"z":1448.98,"cluster":5},
    {"title":"A* search algorithm","x":-526.80,"y":-38.09,"z":1414.52,"cluster":4},
    {"title":"A.I. Artificial Intelligence","x":-322.93,"y":106.24,"z":1377.15,"cluster":0},
    {"title":"AAAI","x":-481.02,"y":71.68,"z":1437.58,"cluster":4},
    {"title":"ABB","x":-497.57,"y":-37.01,"z":1285.62,"cluster":1},
    {"title":"ACM Computing Classification","x":-417.85,"y":-117.26,"z":1408.48,"cluster":3},
    {"title":"ACM FAccT","x":-469.13,"y":-108.60,"z":1437.90,"cluster":3},
    {"title":"ACM SIGEVO","x":-471.08,"y":-104.72,"z":1364.20,"cluster":3},
    {"title":"SIGPLAN","x":-496.98,"y":-25.93,"z":1368.62,"cluster":4},
    {"title":"AI-assisted software dev","x":-417.77,"y":66.34,"z":1399.94,"cluster":4},
    {"title":"AI Futures Project","x":-391.63,"y":124.41,"z":1325.02,"cluster":4},
    {"title":"AI Overviews","x":-432.85,"y":141.59,"z":1407.50,"cluster":4},
    {"title":"AI Safety Institute","x":-446.30,"y":47.25,"z":1293.42,"cluster":1},
    {"title":"AI Safety Summit","x":-512.13,"y":36.92,"z":1265.98,"cluster":1},
    {"title":"AI Seoul Summit","x":-494.09,"y":106.54,"z":1287.61,"cluster":1}
]

# Embedded viewer HTML
VIEWER_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Debug Testing</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
            background: #050508;
            color: #fff;
            overflow: hidden;
        }
        #container { position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; }
        
        #ui {
            position: fixed;
            top: 20px;
            left: 20px;
            z-index: 100;
        }
        
        #ui h1 {
            font-size: 1.4rem;
            font-weight: 700;
            margin-bottom: 5px;
        }
        
        #ui p {
            font-size: 0.7rem;
            opacity: 0.5;
        }
        
        #status {
            position: fixed;
            top: 20px;
            right: 20px;
            background: rgba(0,0,0,0.7);
            padding: 10px 15px;
            border-radius: 6px;
            font-size: 0.75rem;
            z-index: 100;
        }
        
        #status.loading { border-left: 3px solid #f59e0b; }
        #status.ready { border-left: 3px solid #10b981; }
        #status.error { border-left: 3px solid #ef4444; }
        
        #tooltip {
            position: fixed;
            background: rgba(0,0,0,0.9);
            border: 1px solid rgba(255,255,255,0.2);
            padding: 10px 14px;
            border-radius: 6px;
            pointer-events: none;
            opacity: 0;
            transition: opacity 0.15s;
            z-index: 200;
            max-width: 280px;
        }
        
        #tooltip.visible { opacity: 1; }
        #tooltip .title { font-weight: 600; margin-bottom: 4px; }
        #tooltip .cluster { font-size: 0.7rem; opacity: 0.6; }
        
        #controls {
            position: fixed;
            bottom: 20px;
            right: 20px;
            font-size: 0.65rem;
            opacity: 0.4;
        }
    </style>
</head>
<body>
    <div id="container"></div>
    
    <div id="ui">
        <h1>Knowledge Cosmos</h1>
        <p>Semantic space visualization</p>
    </div>
    
    <div id="status" class="loading">Loading...</div>
    
    <div id="tooltip">
        <div class="title"></div>
        <div class="cluster"></div>
    </div>
    
    <div id="controls">Drag to rotate · Scroll to zoom · Hover for details</div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script>
    (async function() {
        const status = document.getElementById('status');
        const tooltip = document.getElementById('tooltip');
        let galaxyData = [];
        
        // Load data
        try {
            status.textContent = 'Fetching data...';
            const response = await fetch('/galaxy.json');
            if (!response.ok) throw new Error('HTTP ' + response.status);
            galaxyData = await response.json();
            status.textContent = `Loaded ${galaxyData.length} nodes`;
            status.className = 'ready';
        } catch (e) {
            status.textContent = 'Error: ' + e.message;
            status.className = 'error';
            console.error('Failed to load galaxy.json:', e);
            return;
        }
        
        // Colors per cluster
        const COLORS = [
            0xFF6B6B, 0x4ECDC4, 0xFFE66D, 0x95E1D3, 0xDDA0DD, 0x87CEEB,
            0xFFA07A, 0x98D8C8, 0xF7DC6F, 0xBB8FCE, 0x85C1E9, 0xF8B500
        ];
        
        // Scene setup 
        const container = document.getElementById('container');
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x050508);
        scene.fog = new THREE.FogExp2(0x050508, 0.0008);
        
        // Calculate center of data
        let cx = 0, cy = 0, cz = 0;
        galaxyData.forEach(p => { cx += p.x; cy += p.y; cz += p.z; });
        cx /= galaxyData.length;
        cy /= galaxyData.length;
        cz /= galaxyData.length;
        
        console.log('Data center:', cx, cy, cz);
        
        // Camera
        const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 1, 10000);
        camera.position.set(cx + 350, cy + 200, cz + 350);
        camera.lookAt(cx, cy, cz);
        
        // Renderer
        const renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setSize(innerWidth, innerHeight);
        renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
        container.appendChild(renderer.domElement);
        
        // Create points
        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(galaxyData.length * 3);
        const colors = new Float32Array(galaxyData.length * 3);
        
        galaxyData.forEach((node, i) => {
            positions[i * 3] = node.x;
            positions[i * 3 + 1] = node.y;
            positions[i * 3 + 2] = node.z;
            
            const color = new THREE.Color(COLORS[Math.abs(node.cluster) % COLORS.length]);
            colors[i * 3] = color.r;
            colors[i * 3 + 1] = color.g;
            colors[i * 3 + 2] = color.b;
        });
        
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        
        const material = new THREE.PointsMaterial({
            size: 12,
            vertexColors: true,
            sizeAttenuation: true,
            transparent: true,
            opacity: 0.9
        });
        
        const points = new THREE.Points(geometry, material);
        scene.add(points);
        
        // Add some ambient dust
        const dustGeo = new THREE.BufferGeometry();
        const dustPos = new Float32Array(500 * 3);
        for (let i = 0; i < 500; i++) {
            dustPos[i * 3] = cx + (Math.random() - 0.5) * 800;
            dustPos[i * 3 + 1] = cy + (Math.random() - 0.5) * 400;
            dustPos[i * 3 + 2] = cz + (Math.random() - 0.5) * 800;
        }
        dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
        const dustMat = new THREE.PointsMaterial({ size: 1, color: 0x333344, transparent: true, opacity: 0.5 });
        scene.add(new THREE.Points(dustGeo, dustMat));
        
        // Simple orbit controls
        let isDragging = false;
        let prevMouse = { x: 0, y: 0 };
        let spherical = { theta: Math.PI / 4, phi: Math.PI / 3, radius: 500 };
        const target = { x: cx, y: cy, z: cz };
        
        function updateCamera() {
            camera.position.x = target.x + spherical.radius * Math.sin(spherical.phi) * Math.sin(spherical.theta);
            camera.position.y = target.y + spherical.radius * Math.cos(spherical.phi);
            camera.position.z = target.z + spherical.radius * Math.sin(spherical.phi) * Math.cos(spherical.theta);
            camera.lookAt(target.x, target.y, target.z);
        }
        
        renderer.domElement.addEventListener('mousedown', e => {
            isDragging = true;
            prevMouse = { x: e.clientX, y: e.clientY };
        });
        
        renderer.domElement.addEventListener('mousemove', e => {
            // Tooltip
            const mouse = new THREE.Vector2(
                (e.clientX / innerWidth) * 2 - 1,
                -(e.clientY / innerHeight) * 2 + 1
            );
            
            const raycaster = new THREE.Raycaster();
            raycaster.params.Points.threshold = 15;
            raycaster.setFromCamera(mouse, camera);
            const hits = raycaster.intersectObject(points);
            
            if (hits.length > 0) {
                const node = galaxyData[hits[0].index];
                tooltip.querySelector('.title').textContent = node.title;
                tooltip.querySelector('.cluster').textContent = node.label || ('Cluster ' + node.cluster);
                tooltip.style.left = e.clientX + 15 + 'px';
                tooltip.style.top = e.clientY + 15 + 'px';
                tooltip.classList.add('visible');
            } else {
                tooltip.classList.remove('visible');
            }
            
            // Drag rotation
            if (!isDragging) return;
            
            const dx = e.clientX - prevMouse.x;
            const dy = e.clientY - prevMouse.y;
            
            spherical.theta -= dx * 0.01;
            spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1, spherical.phi + dy * 0.01));
            
            updateCamera();
            prevMouse = { x: e.clientX, y: e.clientY };
        });
        
        renderer.domElement.addEventListener('mouseup', () => isDragging = false);
        renderer.domElement.addEventListener('mouseleave', () => isDragging = false);
        
        renderer.domElement.addEventListener('wheel', e => {
            e.preventDefault();
            spherical.radius = Math.max(100, Math.min(2000, spherical.radius + e.deltaY * 0.5));
            updateCamera();
        }, { passive: false });
        
        window.addEventListener('resize', () => {
            camera.aspect = innerWidth / innerHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(innerWidth, innerHeight);
        });
        
        // Animation
        function animate() {
            requestAnimationFrame(animate);
            renderer.render(scene, camera);
        }
        
        updateCamera();
        animate();
        
        console.log('Cosmos initialized with', galaxyData.length, 'nodes');
    })();
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("=" * 60)
    print("TEST SERVER")
    print("=" * 60)
    print(f"Base directory: {BASE_DIR}")
    print()
    print("Looking for galaxy.json in:")
    for path in [
        os.path.join(BASE_DIR, 'galaxy.json'),
        os.path.join(BASE_DIR, 'public', 'galaxy.json'),
        os.path.join(BASE_DIR, 'data', 'galaxy.json'),
    ]:
        exists = "✓ FOUND" if os.path.exists(path) else "✗ not found"
        print(f"  {path} - {exists}")
    print()
    print("Starting server at http://localhost:5000")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)