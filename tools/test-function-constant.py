#!/usr/bin/env python3
"""Check the frontend function-constant class against the Metal ABI."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'NativeBridgeMetalFrontend.mm').read_text()
start = source.index('@interface NBFunctionConstant :')
end = source.index('@end', source.index('@implementation NBFunctionConstant', start)) + len('@end')
program = '''#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
''' + source[start:end] + '''
int main(void) {
  @autoreleasepool {
    NBFunctionConstant *constant = [NBFunctionConstant new];
    if (![constant isKindOfClass:MTLFunctionConstant.class] ||
        ![constant respondsToSelector:@selector(required)]) return 1;
    constant.required = YES;
    if (![(MTLFunctionConstant *)constant required]) return 2;
    constant.required = NO;
    if ([(MTLFunctionConstant *)constant required]) return 3;
  }
  return 0;
}
'''
with tempfile.TemporaryDirectory() as directory:
    src = Path(directory) / 'test.mm'
    exe = Path(directory) / 'test'
    src.write_text(program)
    subprocess.run(['xcrun', 'clang++', '-std=c++17', '-fobjc-arc', '-Wall', '-Wextra', '-Werror',
                    str(src), '-framework', 'Foundation', '-framework', 'Metal', '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print('PASS: function constant Metal class and required getter')
