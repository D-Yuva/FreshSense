import 'dart:convert';
import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'package:flutter_spinkit/flutter_spinkit.dart';

void main() {
  runApp(const FreshSenseApp());
}

class FreshSenseApp extends StatelessWidget {
  const FreshSenseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'FreshSense',
      theme: ThemeData(primarySwatch: Colors.green, useMaterial3: true),
      home: const FreshSenseHome(),
    );
  }
}

class FreshSenseHome extends StatefulWidget {
  const FreshSenseHome({super.key});

  @override
  State<FreshSenseHome> createState() => _FreshSenseHomeState();
}

class _FreshSenseHomeState extends State<FreshSenseHome> {
  File? _image;
  final _picker = ImagePicker();
  bool _loading = false;
  Map<String, dynamic>? _result;

  // Change this to your server's IP if testing on a real device
  final String _apiUrl = "http://127.0.0.1:5001";

  Future<void> _pickImage(ImageSource source) async {
    final pickedFile = await _picker.pickImage(source: source);
    if (pickedFile != null) {
      setState(() {
        _image = File(pickedFile.path);
        _result = null;
      });
      _getPrediction(pickedFile);
    }
  }

  Future<void> _getPrediction(XFile imageFile) async {
    setState(() => _loading = true);
    
    try {
      var request = http.MultipartRequest('POST', Uri.parse('$_apiUrl/predict'));
      request.files.add(await http.MultipartFile.fromPath('image', imageFile.path));
      
      var response = await request.send();
      if (response.statusCode == 200) {
        final respStr = await response.stream.bytesToString();
        setState(() {
          _result = json.decode(respStr);
          _loading = false;
        });
      } else {
        _showError("Server responded with code: ${response.statusCode}");
      }
    } catch (e) {
      _showError("Failed to connect to server: $e");
    } finally {
      setState(() => _loading = false);
    }
  }

  void _showError(String message) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(message)));
    setState(() => _loading = false);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("FreshSense AI")),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (_image != null)
              Image.file(_image!, height: 300, fit: BoxFit.cover)
            else
              const Placeholder(fallbackHeight: 200),
            
            const SizedBox(height: 20),
            
            if (_loading)
              const Center(child: SpinKitPulse(color: Colors.green, size: 50.0))
            else if (_result != null)
              _buildResultCard()
            else
              const Text("Select or capture an image to check freshness", textAlign: TextAlign.center),
            
            const SizedBox(height: 20),
            
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceEvenly,
              children: [
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text("Camera"),
                ),
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text("Gallery"),
                ),
              ],
            )
          ],
        ),
      ),
    );
  }

  Widget _buildResultCard() {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          children: [
            Text("Class: ${_result!['class']}", style: const TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
            Text("Freshness Score: ${_result!['score']}%", style: const TextStyle(fontSize: 18, color: Colors.blue)),
            const SizedBox(height: 10),
            Text(_result!['explanation'], style: const TextStyle(fontStyle: FontStyle.italic)),
            const SizedBox(height: 20),
            const Text("Defect Heatmap (Grad-CAM):"),
            const SizedBox(height: 10),
            Image.network("$_apiUrl${_result!['heatmap_url']}", height: 250),
          ],
        ),
      ),
    );
  }
}
