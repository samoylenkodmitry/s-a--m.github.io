---
layout: leetcode-entry
title: "3738. Longest Non-Decreasing Subarray After Replacing at Most One Element"
permalink: "/leetcode/problem/2026-12-16-3738-longest-non-decreasing-subarray-after-replacing-at-most-one-element/"
leetcode_ui: true
entry_slug: "2026-12-16-3738-longest-non-decreasing-subarray-after-replacing-at-most-one-element"
---

[3738. Longest Non-Decreasing Subarray After Replacing at Most One Element](https://leetcode.com/problems/longest-non-decreasing-subarray-after-replacing-at-most-one-element/solutions/8649897/kotlin-rust-by-samoylenkodmitry-4lnm/) medium
[substack](https://dmitriisamoilenko.substack.com/p/16122026-3738-longest-non-decreasing?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/55y656dcKFM)

https://dmitrysamoylenko.com/leetcode/

![16.12.2026.webp](/assets/leetcode_daily_images/16.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1574

#### Problem TLDR

Max increasing subarray after one change

#### Intuition

Use hint: make prefix and suffix on non decreasing lengths. Iterate and combine them and +1.
Single pass solution: keep track of
* streak - count non decreasing so far
* prevStreak - used to bridge
* priorEdit - to continue extending if we bridged something

#### Approach

* the prefix-suffix solution is much simpler to write

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun longestSubarray(n: IntArray) = run {
        var streak = 1; var priorEdit = 1; var prevStreak = 0
        (1..<n.size).maxOfOrNull { i ->
            val bridge = if (i > 1 && n[i] >= n[i - 2]) prevStreak + 2 else 0
            prevStreak = streak; val extendOrNew = if (n[i] >= n[i - 1]) { streak++; priorEdit + 1 } else { streak = 1; 2 }
            priorEdit = max(bridge, extendOrNew); max(prevStreak + 1, priorEdit)
        } ?: 1
    }
```
```rust
    pub fn longest_subarray(n: Vec<i32>) -> i32 {
        let (mut r, mut s, mut e, mut p) = (1, 1, 1, 0);
        for i in 1..n.len() {
            e = max(
                (i > 1 && n[i] >= n[i - 2]) as i32 * (p + 2),
                { p = s; if n[i] >= n[i - 1] { s += 1; e + 1 } else { s = 1; 2 } },
            );
            r = r.max(e).max(p + 1)
        }; r
    }
```

