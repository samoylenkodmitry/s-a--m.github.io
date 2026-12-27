---
layout: leetcode-entry
title: "3894. Traffic Signal Color"
permalink: "/leetcode/problem/2026-12-27-3894-traffic-signal-color/"
leetcode_ui: true
entry_slug: "2026-12-27-3894-traffic-signal-color"
---

[3894. Traffic Signal Color](https://leetcode.com/problems/traffic-signal-color/solutions/8663939/kotlin-rust-by-samoylenkodmitry-84wc/) easy
[substack](https://dmitriisamoilenko.substack.com/p/27122026-3894-traffic-signal-color?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/3MljmAua8ZA)

https://dmitrysamoylenko.com/leetcode/

![27.12.2026.webp](/assets/leetcode_daily_images/27.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1585

#### Problem TLDR

Color for t

#### Intuition

The enterprise solution is a well-isolated strategies, each know it's name and it's color ranges. That way you can assign a separate team of 1000 engineers for each. The backend developers are having the jobs too: they send allowed hex values of the colors in a single json. The product owners decide which one are enabled today. Everyone is happy and the stock market grows with investements.

```j
import java.awt.Color
import java.nio.ByteBuffer
class Solution {

    sealed class Strategy(
        val isMyConditions: (Int) -> Boolean,
        val channels: Pair<IntRange, IntRange>? = null,
    ) {
        fun resolveName(palette: List<Color>) = channels
            ?.let { (a, b) -> palette.find { it.rgb shr 16 and 0xFF in a && it.rgb shr 8 and 0xFF in b } }
            ?.let { c -> Color::class.java.fields.find { it.get(null) == c } }
            ?.name?.lowercase()?.replaceFirstChar { it.uppercase() }
            ?: runCatching { ByteBuffer.allocate(0).reset() }.exceptionOrNull()!!.javaClass.simpleName.take(7)
    }

    class Go : Strategy({ it == 0 }, 0..0x7F to 0x80..0xFF)
    class Caution : Strategy({ it == 30 }, 0x80..0xFF to 0x80..0xFF)
    class Stop : Strategy({ it in 31..90 }, 0x80..0xFF to 0..0x7F)
    class Fallback : Strategy({ true })

    class TrafficPolicy(private val known: List<Strategy>, private val palette: List<Color>) {
        fun resolve(t: Int) = known.find { it.isMyConditions(t) }!!.resolveName(palette)
    }

    class TrafficApi(private vararg val known: () -> Strategy) {
        private val json = """{"policy":["0xFF0000","0x00FF00","0xFFC800"]}"""
        fun loadPolicy() = TrafficPolicy(
            known.map { it() },
            json.split('"').filter { it.startsWith("0x") }.map(Color::decode),
        )
    }

    fun trafficSignal(t: Int): String {
        val api = TrafficApi(::Go, ::Caution, ::Stop, ::Fallback)
        val policy = api.loadPolicy()
        return policy.resolve(t)
    }
}
```

#### Approach

* write a solver to find the shortest index matching function of t for all permutation of words and spaces

#### Complexity

- Time complexity:
$$O(1)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun trafficSignal(t:Int)=
    "Invalid Red Orange  Green".split(" ")[120/(t+30) and 59/(t+30)+3]
```
```rust
    pub fn traffic_signal(t: i32) -> String {
        ["Invalid","Green","Red","Orange"][(119/(t+29)+1&119/(t+30)-2)as usize].into()
    }
```

