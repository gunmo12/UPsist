import 'dart:typed_data';
import 'package:flutter_test/flutter_test.dart';
import 'package:upsist_mobile/voice_practice.dart';

void main() {
  test('PCM stream is wrapped in 16kHz mono PCM16 WAV', () {
    final pcm = Uint8List.fromList([1, 2, 3, 4]);
    final wav = pcmToWav(pcm);
    final header = ByteData.sublistView(wav);
    expect(wav.length, 48);
    expect(header.getUint32(24, Endian.little), 16000);
    expect(header.getUint16(22, Endian.little), 1);
    expect(header.getUint32(40, Endian.little), 4);
    expect(wav.sublist(44), pcm);
  });
}
