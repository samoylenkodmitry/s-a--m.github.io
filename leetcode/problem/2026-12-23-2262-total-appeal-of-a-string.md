---
layout: leetcode-entry
title: "2262. Total Appeal of A String"
permalink: "/leetcode/problem/2026-12-23-2262-total-appeal-of-a-string/"
leetcode_ui: true
entry_slug: "2026-12-23-2262-total-appeal-of-a-string"
---

[2262. Total Appeal of A String](https://leetcode.com/problems/total-appeal-of-a-string/solutions/8658507/kotlin-rust-by-samoylenkodmitry-ctz9/) hard
[substack](https://dmitriisamoilenko.substack.com/p/23122026-2262-total-appeal-of-a-string?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/5olKxRA3shY)

https://dmitrysamoylenko.com/leetcode/

![23.12.2026.webp](/assets/leetcode_daily_images/23.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1581

#### Problem TLDR

Uniq chars of all substrings

#### Intuition

```j
    // a b b c a c b b b c a
    // 1
    // 2 1
    // 2 1 1
    // 3 2 2 1
    // 3 3 3 2 1
    // 3 3 3 2 2 1
    // 3 3 3 3 3 2 1
    // 3 3 3 3 3 2 1 1
    // 3 3 3 3 3 2 1 1 1
    // 3 3 3 3 3 2 2 2 2 1
    // 3 3 3 3 3 3 3 3 3 2 1
```
Used the hints.
One way: count individual subarray counts for each letter separately, they are as many as this letter first start position, every prefix has it as suffix.
Another way: maintain count that grows with each letter, new letter doesn't change any prefix before the last occurence, and changes every subarray starting between last..i.

#### Approach

* store 1-indexed positions makes 0 a valid number

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun appealSum(s: String) = LongArray(26)
    .run {s.indices.sumOf{ set(s[it]-'a', it+1L); sum()}}
```
```rust
    pub fn appeal_sum(s: String) -> i64 {
        let(mut f,mut c)=([0;128],0);s.bytes().zip(1..).map(|(b,i)|{c+=i-f[b as usize];f[b as usize]=i;c}).sum()
    }
```

