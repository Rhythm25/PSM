#include <catch2/catch.hpp>
#include <logger.h>

TEST_CASE("Logger", "[logger]") {
    PSDR_ASSERT_MSG(1 < 0, "test error message");
}