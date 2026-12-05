---
layout: leetcode-entry
title: "3561. Resulting String After Adjacent Removals"
permalink: "/leetcode/problem/2026-12-05-3561-resulting-string-after-adjacent-removals/"
leetcode_ui: true
entry_slug: "2026-12-05-3561-resulting-string-after-adjacent-removals"
---

[3561. Resulting String After Adjacent Removals](https://leetcode.com/problems/resulting-string-after-adjacent-removals/solutions/8635256/kotlin-rust-by-samoylenkodmitry-8l6w/) medium
[substack](https://dmitriisamoilenko.substack.com/p/05122026-3561-resulting-string-after?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/A8sXbQQRIUU)

https://dmitrysamoylenko.com/leetcode/

![05.12.2026.webp](/assets/leetcode_daily_images/05.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1563

#### Problem TLDR

Remove leftmost abc-adjucent pairs

#### Intuition

Use stack

#### Approach

* Rust: split_off clears the string

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun resultingString(s: String) = buildString {
        for (c in s) if (any() && abs(last() - c) % 24 == 1)
            deleteAt(lastIndex) else append(c)
    }
```
```rust
    pub fn resulting_string(mut s: String) -> String {
        for c in s.split_off(0).bytes() {
            if s.ends_with(|p| c.abs_diff(p as _) % 24 == 1) { s.pop(); } else { s.push(c as _) }
        }; s
    }
```

