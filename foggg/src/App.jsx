import React, { useState, useRef, useEffect } from 'react';
import { Camera, Video, Save, Square, Upload } from 'lucide-react';

const FogRemovalSystem = () => {
  const [isProcessing, setIsProcessing] = useState(false);
  const [status, setStatus] = useState('Ready');
  const [model, setModel] = useState(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  
  const videoRef = useRef(null);
  const dehazedCanvasRef = useRef(null);
  const displayRef = useRef(null);
  const streamRef = useRef(null);
  const animationRef = useRef(null);
  const fileInputRef = useRef(null);
  const processingRef = useRef(false);
  const API_ENDPOINT = 'http://172.16.110.39:5000/process_frame';
  const apiInFlightRef = useRef(false);
  const lastSentAtRef = useRef(0);
  const minIntervalMs = 200; // throttle backend calls (≈5 FPS)
  const latestProcessedImageRef = useRef({ img: null, at: 0 });

  // Load TensorFlow.js and model
  useEffect(() => {
    const loadModel = async () => {
      try {
        // Load TensorFlow.js
        const tf = await import('@tensorflow/tfjs');
        await tf.ready();
        
        setStatus('Loading model...');
        
        // ============================================================
        // REPLACE YOUR MODEL HERE - Choose ONE option:
        // ============================================================
        
        // OPTION 1: Load converted TensorFlow.js model from local files
        // First convert your Keras model using: tensorflowjs_converter
        // Place the model files in public/model/ folder
        // const loadedModel = await tf.loadLayersModel('/model/model.json');
        
        // OPTION 2: Load model from a URL (if hosted online)
        // const loadedModel = await tf.loadLayersModel('https://yourserver.com/model/model.json');
        
        // OPTION 3: Use Backend API (Recommended for complex models)
        // If you are using a backend API, don't set a TFJS model here.
        // We'll render the live preview without a model, and you can wire
        // up backend processing later.
        const loadedModel = null;
        
        // TEMPORARY DEMO MODEL (Remove this when you add your model)
        // const loadedModel = tf.sequential({
        //   layers: [
        //     tf.layers.conv2d({
        //       inputShape: [256, 256, 3],
        //       filters: 32,
        //       kernelSize: 3,
        //       activation: 'relu',
        //       padding: 'same'
        //     }),
        //     tf.layers.conv2d({
        //       filters: 3,
        //       kernelSize: 3,
        //       activation: 'sigmoid',
        //       padding: 'same'
        //     })
        //   ]
        // });
        
        // ============================================================
        
        setModel(loadedModel);
        setModelLoaded(true);
        setStatus('Model loaded - Ready');
      } catch (error) {
        console.error('Error loading model:', error);
        setStatus('Error loading model');
      }
    };

    loadModel();

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
      }
    };
  }, []);

  const preprocessFrame = async (imageData, tf) => {
    return tf.tidy(() => {
      // Convert to tensor
      let tensor = tf.browser.fromPixels(imageData);
      
      // Resize to model input size (adjust based on your model)
      tensor = tf.image.resizeBilinear(tensor, [256, 256]);
      
      // Normalize to [0, 1]
      tensor = tensor.div(255.0);
      
      // Add batch dimension
      tensor = tensor.expandDims(0);
      
      return tensor;
    });
  };

  const postprocessFrame = async (tensor, tf) => {
    return tf.tidy(() => {
      // Remove batch dimension
      let output = tensor.squeeze();
      
      // Clip values
      output = output.clipByValue(0, 1);
      
      // Scale to [0, 255]
      output = output.mul(255);
      
      return output;
    });
  };

  const processFrame = async () => {
    if (!processingRef.current || !videoRef.current) return;
    // frame loop

    const video = videoRef.current;
    const dehazedCanvas = dehazedCanvasRef.current;

    if (!dehazedCanvas) return;

    const dehazedCtx = dehazedCanvas.getContext('2d');

    // Wait until the browser knows the video dimensions
    if (!video.videoWidth || !video.videoHeight) {
      animationRef.current = requestAnimationFrame(processFrame);
      return;
    }

    // Ensure canvas tracks the display holder size (for full coverage)
    const holder = displayRef.current;
    if (holder && (dehazedCanvas.width !== holder.clientWidth || dehazedCanvas.height !== holder.clientHeight)) {
      dehazedCanvas.width = holder.clientWidth;
      dehazedCanvas.height = holder.clientHeight;
    }

    // Decide what to draw: latest processed frame if recent, else raw video
    const nowDraw = Date.now();
    const processedFresh =
      latestProcessedImageRef.current.img &&
      nowDraw - latestProcessedImageRef.current.at < 1000; // consider fresh within 1s

    dehazedCtx.clearRect(0, 0, dehazedCanvas.width, dehazedCanvas.height);
    const source = processedFresh ? latestProcessedImageRef.current.img : video;
    const srcW = source.videoWidth || source.width;
    const srcH = source.videoHeight || source.height;
    const dstW = dehazedCanvas.width;
    const dstH = dehazedCanvas.height;
    if (srcW && srcH && dstW && dstH) {
      const scale = Math.max(dstW / srcW, dstH / srcH);
      const drawW = Math.ceil(srcW * scale);
      const drawH = Math.ceil(srcH * scale);
      const drawX = Math.floor((dstW - drawW) / 2);
      const drawY = Math.floor((dstH - drawH) / 2);
      dehazedCtx.drawImage(source, drawX, drawY, drawW, drawH);
    }

    try {
      if (model && typeof model.predict === 'function') {
        // Create temporary canvas for getting image data for the model only
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = video.videoWidth;
        tempCanvas.height = video.videoHeight;
        const tempCtx = tempCanvas.getContext('2d');
        tempCtx.drawImage(video, 0, 0);
        const imageData = tempCtx.getImageData(0, 0, tempCanvas.width, tempCanvas.height);
        const tf = await import('@tensorflow/tfjs');
        const inputTensor = await preprocessFrame(imageData, tf);
        const outputTensor = await model.predict(inputTensor);
        const processedTensor = await postprocessFrame(outputTensor, tf);
        await tf.browser.toPixels(processedTensor, dehazedCanvas);
        inputTensor.dispose();
        outputTensor.dispose();
        processedTensor.dispose();
      } else if (API_ENDPOINT) {
        // Throttled, non-blocking send to backend
        const now = Date.now();
        if (!apiInFlightRef.current && now - lastSentAtRef.current >= minIntervalMs) {
          apiInFlightRef.current = true;
          lastSentAtRef.current = now;

          // Downscale before sending to reduce payload
          const tempCanvas = document.createElement('canvas');
          const scaleW = 256; // backend will resize exactly as needed
          const scaleH = Math.round((video.videoHeight / video.videoWidth) * scaleW);
          tempCanvas.width = scaleW;
          tempCanvas.height = scaleH;
          const tempCtx = tempCanvas.getContext('2d');
          tempCtx.drawImage(video, 0, 0, scaleW, scaleH);
          const dataUrl = tempCanvas.toDataURL('image/jpeg', 0.7);

          fetch(API_ENDPOINT, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ frame: dataUrl })
          })
            .then(res => res.json())
            .then(json => {
              if (json && json.frame) {
                const img = new Image();
                img.onload = () => {
                  latestProcessedImageRef.current = { img, at: Date.now() };
                };
                img.src = json.frame;
              }
            })
            .catch(() => {
              // ignore; fallback is already drawn
            })
            .finally(() => {
              apiInFlightRef.current = false;
            });
        }

        //
      }
      animationRef.current = requestAnimationFrame(processFrame);
    } catch (error) {
      console.error('Error processing frame:', error);
      dehazedCtx.drawImage(video, 0, 0);
      animationRef.current = requestAnimationFrame(processFrame);
    }
  };

  const startCamera = async () => {
    try {
      setStatus('Starting camera...');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: true
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        // Ensure playback actually starts
        const playPromise = videoRef.current.play();
        if (playPromise && typeof playPromise.then === 'function') {
          playPromise.catch(() => {});
        }
        streamRef.current = stream;
        setIsProcessing(true);
        processingRef.current = true;
        setStatus('Camera running');
        
        // Start processing when the video can render frames
        const startIfReady = () => {
          if (videoRef.current && videoRef.current.videoWidth > 0) {
            const c = dehazedCanvasRef.current;
            const holder = displayRef.current;
            if (c && holder) {
              c.width = holder.clientWidth;
              c.height = holder.clientHeight;
            }
            processFrame();
          }
        };
        videoRef.current.onloadedmetadata = startIfReady;
        videoRef.current.oncanplay = startIfReady;
        videoRef.current.onplaying = startIfReady;
      }
    } catch (error) {
      console.error('Error accessing camera:', error);
      setStatus('Error: Could not access camera');
    }
  };

  const stopCamera = () => {
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
    }
    
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    
    setIsProcessing(false);
    processingRef.current = false;
    setStatus('Camera stopped');
  };

  const loadVideo = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      const url = URL.createObjectURL(file);
      if (videoRef.current) {
        videoRef.current.srcObject = null;
        videoRef.current.src = url;
        videoRef.current.play();
        setIsProcessing(true);
        setStatus('Processing video');
        
        videoRef.current.onloadedmetadata = () => {
          processFrame();
        };
      }
    }
  };

  const saveFrame = () => {
    const dehazedCanvas = dehazedCanvasRef.current;
    
    if (!dehazedCanvas) return;

    // Download
    dehazedCanvas.toBlob((blob) => {
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `fog-removal-${Date.now()}.png`;
      a.click();
      URL.revokeObjectURL(url);
      setStatus('Frame saved');
    });
  };

  return (
    <div className="min-h-screen bg-gray-100">
      {/* Header */}
      <div className="bg-gradient-to-r from-slate-800 to-slate-700 text-white py-6 shadow-lg">
        <div className="container mx-auto px-4">
          <h1 className="text-4xl font-bold flex items-center gap-3">
            🚗 Fog Removal System
          </h1>
          <p className="text-slate-300 mt-2 text-lg">
            Live Dehazed Stream from Your Vehicle Camera
          </p>
        </div>
      </div>

      {/* Control Panel */}
      <div className="container mx-auto px-4 mt-6">
        <div className="bg-white rounded-lg shadow-md p-6">
          <div className="flex flex-wrap gap-4 items-center justify-between">
            <div className="flex flex-wrap gap-3">
              <button
                onClick={startCamera}
                disabled={isProcessing || !modelLoaded}
                className="flex items-center gap-2 px-6 py-3 bg-green-600 text-white rounded-lg font-semibold hover:bg-green-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
              >
                <Camera size={20} />
                Start Camera
              </button>
              
              <button
                onClick={stopCamera}
                disabled={!isProcessing}
                className="flex items-center gap-2 px-6 py-3 bg-red-600 text-white rounded-lg font-semibold hover:bg-red-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
              >
                <Square size={20} />
                Stop Camera
              </button>
              
              <button
                onClick={loadVideo}
                disabled={isProcessing || !modelLoaded}
                className="flex items-center gap-2 px-6 py-3 bg-blue-600 text-white rounded-lg font-semibold hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
              >
                <Upload size={20} />
                Load Video
              </button>
              
              <button
                onClick={saveFrame}
                disabled={!isProcessing}
                className="flex items-center gap-2 px-6 py-3 bg-orange-600 text-white rounded-lg font-semibold hover:bg-orange-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
              >
                <Save size={20} />
                Save Frame
              </button>
            </div>
            
            <div className="text-right">
              <span className={`text-lg font-semibold ${
                status.includes('Error') ? 'text-red-600' : 
                status.includes('running') ? 'text-green-600' : 
                'text-slate-700'
              }`}>
                {status}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Video Display - Single Canvas */}
      <div className="container mx-auto px-4 mt-6 pb-8">
        <div className="max-w-6xl mx-auto">
          <div className="bg-white rounded-lg shadow-lg overflow-hidden">
            <div className="bg-slate-700 text-white px-4 py-3 font-semibold text-lg">
              Dehazed Stream (Clear)
            </div>
            <div ref={displayRef} className="bg-black" style={{ width: '100%', height: '70vh' }}>
              <canvas
                ref={dehazedCanvasRef}
                className="w-full h-full block"
              />
            </div>
          </div>
        </div>
      </div>

      {/* Hidden elements */}
      <video
        ref={videoRef}
        className="hidden"
        playsInline
        muted
      />
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        onChange={handleFileChange}
        className="hidden"
      />
    </div>
  );
};

export default FogRemovalSystem;