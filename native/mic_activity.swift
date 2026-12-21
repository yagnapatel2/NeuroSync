import Foundation
import CoreAudio
import Darwin

enum ScannerError: Error {
    case coreAudio(OSStatus)
}

func check(_ status: OSStatus) throws {
    if status != noErr {
        throw ScannerError.coreAudio(status)
    }
}

func readValue(
    _ object: AudioObjectID,
    _ selector: AudioObjectPropertySelector
) throws -> UInt32 {

    var address = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )

    var value: UInt32 = 0
    var size = UInt32(MemoryLayout<UInt32>.size)

    try check(
        AudioObjectGetPropertyData(
            object,
            &address,
            0,
            nil,
            &size,
            &value
        )
    )

    return value
}

@available(macOS 14.2, *)
func activeInputs(excluding ownPID: UInt32) throws -> [UInt32] {

    var address = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyProcessObjectList,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )

    var size: UInt32 = 0

    try check(
        AudioObjectGetPropertyDataSize(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            &size
        )
    )

    if size == 0 {
        return []
    }

    var objects = [AudioObjectID](
        repeating: 0,
        count: Int(size) / MemoryLayout<AudioObjectID>.size
    )

    try objects.withUnsafeMutableBytes { buffer in

        try check(
            AudioObjectGetPropertyData(
                AudioObjectID(kAudioObjectSystemObject),
                &address,
                0,
                nil,
                &size,
                buffer.baseAddress!
            )
        )
    }

    var active: [UInt32] = []

    let count = Int(size) / MemoryLayout<AudioObjectID>.size

    for object in objects.prefix(count) {

        let running = try readValue(
            object,
            kAudioProcessPropertyIsRunningInput
        )

        if running != 0 {

            let pid = try readValue(
                object,
                kAudioProcessPropertyPID
            )

            if pid != ownPID {
                active.append(pid)
            }
        }
    }

    return active.sorted()
}

if #available(macOS 14.2, *) {

    let ownPID: UInt32 =
        CommandLine.arguments.count > 1
        ? UInt32(CommandLine.arguments[1]) ?? 0
        : 0

    var previous = ""

    while true {

        let state: String

        do {
            let active = try activeInputs(excluding: ownPID)

            state = active.isEmpty
                ? "CLEAR"
                : "BUSY: " + active.map { String($0) }
                    .joined(separator: ", ")

        } catch {
            state = "UNKNOWN: \(error)"
        }

        if state != previous || ownPID != 0 {
            print(state)
            fflush(stdout)
            previous = state
        }

        Thread.sleep(forTimeInterval: 0.25)
    }

} else {
    print("UNKNOWN: Requires macOS 14.2 or later.")
}
