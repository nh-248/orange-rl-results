#!/usr/bin/env python3
import serial
import time
import sys
import struct

def calculate_crc(data):
    """Calculate Modbus CRC16"""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc

def send_command(ser, command_bytes):
    """Send command and read response"""
    print(f"Sending: {' '.join(f'{b:02x}' for b in command_bytes)}")
    ser.write(command_bytes)
    time.sleep(0.2)
    
    response = ser.read(256)
    if response:
        print(f"Response: {' '.join(f'{b:02x}' for b in response)}")
        return response
    else:
        print("No response received")
        return None

def control_gripper(action):
    try:
        # Open serial connection
        print(f"Connecting to gripper on /tmp/ttyUR...")
        ser = serial.Serial('/tmp/ttyUR', 115200, timeout=2, 
                          bytesize=8, parity='N', stopbits=1)
        print("Connected successfully!")
        
        if action == "activate":
            print("\n=== ACTIVATING GRIPPER ===")
            # Modbus command: Write Multiple Registers (0x10)
            # Slave ID: 0x09, Function: 0x10, Start Reg: 0x03E8, Qty: 0x0003
            cmd = bytearray([0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06])
            cmd.extend([0x01, 0x00, 0x00, 0x00, 0x00, 0x00])  # Activation data
            crc = calculate_crc(cmd)
            cmd.extend(struct.pack('<H', crc))
            send_command(ser, cmd)
            
        elif action == "open":
            print("\n=== OPENING GRIPPER ===")
            # Command to open gripper (position = 0x00)
            cmd = bytearray([0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06])
            cmd.extend([0x09, 0x00, 0x00, 0xFF, 0xFF, 0xFF])  # Open command
            crc = calculate_crc(cmd)
            cmd.extend(struct.pack('<H', crc))
            send_command(ser, cmd)
            
        elif action == "close":
            print("\n=== CLOSING GRIPPER ===")
            # Command to close gripper (position = 0xFF)
            cmd = bytearray([0x09, 0x10, 0x03, 0xE8, 0x00, 0x03, 0x06])
            cmd.extend([0x09, 0x00, 0xFF, 0xFF, 0xFF, 0xFF])  # Close command
            crc = calculate_crc(cmd)
            cmd.extend(struct.pack('<H', crc))
            send_command(ser, cmd)
            
        elif action == "status":
            print("\n=== READING GRIPPER STATUS ===")
            # Read holding registers command
            cmd = bytearray([0x09, 0x03, 0x07, 0xD0, 0x00, 0x06])
            crc = calculate_crc(cmd)
            cmd.extend(struct.pack('<H', crc))
            response = send_command(ser, cmd)
            if response and len(response) >= 15:
                status = response[3]
                position = response[7]
                print(f"Status byte: 0x{status:02x}")
                print(f"Position: {position} (0=open, 255=closed)")
                
        else:
            print("Invalid action. Use: activate, open, close, or status")
            
        ser.close()
        print("Connection closed.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 gripper_control.py [activate|open|close|status]")
        sys.exit(1)
    
    control_gripper(sys.argv[1])

