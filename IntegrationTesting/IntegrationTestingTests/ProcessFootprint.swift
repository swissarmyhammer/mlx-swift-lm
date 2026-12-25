// Copyright © 2026 Apple Inc.

import Darwin

/// The bytes of one GiB.
let bytesPerGiB = 1_073_741_824.0

/// The physical footprint of this process, the memory that Activity Monitor shows for it.
enum ProcessFootprint {
    /// The bytes in use now, or 0 when the kernel gives no answer.
    static var current: UInt64 { info.map { $0.phys_footprint } ?? 0 }

    /// The most bytes in use at one time since the process started, or 0 when the kernel gives
    /// no answer.
    static var peak: UInt64 { info.map { UInt64($0.ledger_phys_footprint_peak) } ?? 0 }

    private static var info: task_vm_info_data_t? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info : nil
    }
}
