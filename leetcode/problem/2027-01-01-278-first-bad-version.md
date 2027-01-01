---
layout: leetcode-entry
title: "278. First Bad Version"
permalink: "/leetcode/problem/2027-01-01-278-first-bad-version/"
leetcode_ui: true
entry_slug: "2027-01-01-278-first-bad-version"
---

[278. First Bad Version](https://leetcode.com/problems/first-bad-version/solutions/8670983/kotlin-rust-by-samoylenkodmitry-qhvd/) easy
[substack](https://dmitriisamoilenko.substack.com/p/01012027-278-first-bad-version?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/VjKeMTAEHRU)

https://dmitrysamoylenko.com/leetcode/

![01.01.2027.webp](/assets/leetcode_daily_images/01.01.2027.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1591

#### Problem TLDR

First bad

#### Intuition

Binary search

#### Approach

* can go with built-in list's binarySearch
* or with bitwise magic

#### Complexity

- Time complexity:
$$O(log(n))$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
class Solution : VersionControl(), List<Int> by listOf() {
    override val size = -1 ushr 1; override fun get(i: Int) = i + 1
    override fun firstBadVersion(n: Int) = -binarySearch(0, n) { if (isBadVersion(it)) 1 else -1 }
}
```
```rust
impl Solution {
    pub fn first_bad_version(&self, n: i32) -> i32 {
        (0..31).rfold(n, |x, i| match x - (1 << i) {
            t @ 1.. if self.isBadVersion(t) => t,
            _ => x,
        })
    }
}
```

