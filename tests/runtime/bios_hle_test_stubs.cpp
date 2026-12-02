// The BIOS HLE unit tests drive bios_hle.cpp without a runner or bus library:
// there is no active bus, so the native-BIOS prefetch latch is never reached.
#include "gba_bus.h"
#include "runtime_arm.h"

// The copy services price themselves from the live wait-state table. Tests
// that check those cycles load real values (bios_copy_timing_test.cpp).
RuntimeWaitTable g_runtime_waits{};

namespace gbarecomp {
gba::GbaBus* active_bus() { return nullptr; }
}
uint32_t gba::GbaBus::prefetch_word(uint32_t, bool) const { return 0; }
