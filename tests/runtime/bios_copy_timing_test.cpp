// bios_copy_timing_tests: the native CpuSet/CpuFastSet services charge what the
// firmware loops cost under the live wait-state table.
//
// Reference: cycles from the SWI vector to the return, measured on mGBA with
// the canonical BIOS, called from THUMB code in IWRAM (IME, timers and DMA off).
// The native path is charged 1+fetch by swi_enter instead of the firmware
// path's 3+fetch, so the service itself must charge the reference + 2.
// Cartridge-ROM block loads (LDM) are charged N-then-S like the interpreter;
// mGBA charges those 2*(S-N) cycles less per LDM, noted per case.
#include "bios_hle.h"
#include "gba_waitstates.h"
#include "runtime_arm.h"

#include <cstdint>
#include <cstdio>
#include <unordered_map>

namespace {
uint64_t charged = 0;
std::unordered_map<uint32_t, uint8_t> memory;
uint8_t peek(uint32_t a) { auto it = memory.find(a); return it == memory.end() ? 0 : it->second; }
}

extern "C" {
ArmCpuState g_cpu{};
int (*g_bios_hle_hook)(uint32_t) = nullptr;
uint8_t bus_read_u8(uint32_t a) { return peek(a); }
uint16_t bus_read_u16(uint32_t a) { return uint16_t(peek(a) | peek(a + 1) << 8); }
uint32_t bus_read_u32(uint32_t a) {
    return uint32_t(bus_read_u16(a)) | uint32_t(bus_read_u16(a + 2)) << 16;
}
void bus_write_u8(uint32_t a, uint8_t v) { memory[a] = v; }
void bus_write_u16(uint32_t a, uint16_t v) { memory[a] = uint8_t(v); memory[a + 1] = uint8_t(v >> 8); }
void bus_write_u32(uint32_t a, uint32_t v) { bus_write_u16(a, uint16_t(v)); bus_write_u16(a + 2, uint16_t(v >> 16)); }
void runtime_tick(uint32_t cycles) { charged += cycles; }
}

namespace {
constexpr uint32_t kCpuSet = 0x0B, kCpuFastSet = 0x0C;
constexpr uint32_t kFill32 = 0x05000000u, kCopy32 = 0x04000000u, kFill16 = 0x01000000u;

int failures = 0;

uint64_t service(uint32_t swi, uint16_t waitcnt, uint32_t src, uint32_t dst,
                 uint32_t ctrl, uint32_t caller, bool thumb) {
    gba::waits_reset(g_runtime_waits);
    gba::waits_apply_waitcnt(g_runtime_waits, waitcnt);
    memory.clear();
    g_cpu = ArmCpuState{};
    g_cpu.R[0] = src; g_cpu.R[1] = dst; g_cpu.R[2] = ctrl;
    g_cpu.R[15] = caller;  // the return address, as swi_enter leaves it
    g_cpu.cpsr = thumb ? 0x3Fu : 0x1Fu;
    charged = 0;
    if (!g_bios_hle_hook(swi)) {
        std::printf("FAIL swi %02X declined\n", swi);
        ++failures;
    }
    return charged;
}

void expect(const char* name, uint32_t swi, uint16_t waitcnt, uint32_t src,
            uint32_t dst, uint32_t ctrl, uint64_t mgba, uint64_t ldm_rom_adjust = 0) {
    const uint64_t want = mgba + 2 + ldm_rom_adjust;
    const uint64_t got = service(swi, waitcnt, src, dst, ctrl, 0x03007002u, true);
    if (got != want) {
        std::printf("FAIL %s: charged %llu, want %llu\n", name,
                    (unsigned long long)got, (unsigned long long)want);
        ++failures;
    }
}
}  // namespace

int main() {
    gba::bios_hle_set_mode(gba::BiosHleMode::On);
    //      name                     swi          WAITCNT  src          dst          ctrl              mGBA
    expect("fill32 iwram->ewram",   kCpuSet,     0x0000, 0x03000100, 0x02020000, kFill32 | 64,     861);
    expect("copy32 ewram->vram",    kCpuSet,     0x4317, 0x02010000, 0x06008000, kCopy32 | 72,     1244);
    expect("copy16 vram->oam",      kCpuSet,     0x0014, 0x06000000, 0x07000100, 16,               270);
    expect("fill16 pal->iwram",     kCpuSet,     0x0000, 0x05000000, 0x03001000, kFill16 | 64,     607);
    expect("fill16 one unit",       kCpuSet,     0x4317, 0x02010000, 0x03001000, kFill16 | 1,      105);
    expect("copy16 rom->iwram",     kCpuSet,     0x4000, 0x08100000, 0x03001000, 64,               1054);
    expect("copy32 count 0",        kCpuSet,     0x4317, 0x03000100, 0x02020000, kCopy32,          80);
    expect("fastcopy iwram->ewram", kCpuFastSet, 0x4317, 0x03000100, 0x02020000, 64,               595);
    expect("fastfill ewram->pal",   kCpuFastSet, 0x0000, 0x02010000, 0x05000100, kFill16 | 72,     295);
    expect("fastcopy rounds to 8",  kCpuFastSet, 0x4317, 0x03000100, 0x06008000, 9,                153);
    expect("fastfill count 0",      kCpuFastSet, 0x4317, 0x02010000, 0x03001000, kFill16,          82);
    // ROM LDM sources: N-then-S is 2*(N-S) = 4 cycles more per LDM than mGBA.
    expect("fill32 rom->ewram",     kCpuSet,     0x4317, 0x08100000, 0x02020000, kFill32 | 16,     286, 4);
    expect("copy32 rom->ewram",     kCpuSet,     0x0000, 0x08100000, 0x02020000, kCopy32 | 64,     1244, 4 * 64);
    expect("fastcopy rom->iwram",   kCpuFastSet, 0x0000, 0x08100000, 0x03001000, 72,               640, 4 * 9);

    // A caller in cartridge ROM pays its own pipeline refill on the return:
    // N+S THUMB fetch waits there instead of the IWRAM caller's zero.
    {
        const uint64_t iwram = service(kCpuSet, 0x4317, 0x03000100, 0x02020000,
                                       kFill32 | 64, 0x03007002u, true);
        const uint64_t rom = service(kCpuSet, 0x4317, 0x03000100, 0x02020000,
                                     kFill32 | 64, 0x08000102u, true);
        // WAITCNT 4317h: WS0 N=3, S=1 wait states.
        if (rom - iwram != 4) {
            std::printf("FAIL rom caller refill: +%llu, want +4\n",
                        (unsigned long long)(rom - iwram));
            ++failures;
        }
    }
    // The 256 KiB EWRAM clear Kingdom Hearts: Chain of Memories runs at boot:
    // mGBA 786532 cycles from a ROM caller (the refill above included). The old
    // nominal cost (2 per word) charged 131082.
    {
        const uint64_t got = service(kCpuSet, 0x4317, 0x03007E30, 0x02000000,
                                     kFill32 | 0x10000, 0x08116B02u, true);
        if (got < 786532 - 8 || got > 786532 + 8) {
            std::printf("FAIL ewram clear: %llu, want 786532 +-8\n", (unsigned long long)got);
            ++failures;
        }
    }
    // The copy itself is unchanged.
    service(kCpuSet, 0, 0x03000100, 0x02020000, 0, 0x03007002u, true);
    memory[0x03000100] = 0xAB; memory[0x03000103] = 0xCD;
    g_cpu.R[0] = 0x03000100; g_cpu.R[1] = 0x02020000; g_cpu.R[2] = kFill32 | 3;
    g_bios_hle_hook(kCpuSet);
    if (bus_read_u32(0x02020008) != 0xCD0000ABu) {
        std::printf("FAIL fill32 data\n");
        ++failures;
    }

    gba::bios_hle_set_mode(gba::BiosHleMode::Off);
    if (failures) {
        std::printf("\n%d failure(s)\n", failures);
        return 1;
    }
    std::printf("bios_copy_timing_tests: OK\n");
    return 0;
}
