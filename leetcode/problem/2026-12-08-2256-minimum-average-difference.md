---
layout: leetcode-entry
title: "2256. Minimum Average Difference"
permalink: "/leetcode/problem/2026-12-08-2256-minimum-average-difference/"
leetcode_ui: true
entry_slug: "2026-12-08-2256-minimum-average-difference"
---

[2256. Minimum Average Difference](https://leetcode.com/problems/minimum-average-difference/solutions/8638933/kotlin-rust-by-samoylenkodmitry-lczz/) medium
[substack](https://dmitriisamoilenko.substack.com/p/08122026-2256-minimum-average-difference?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/Q6h3YUNLGM4)

https://dmitrysamoylenko.com/leetcode/

![08.12.2026.webp](/assets/leetcode_daily_images/08.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1566

#### Problem TLDR

Idx of min(abs(pref_avg-suf_avg))

#### Intuition

Precompute suffix averages.

#### Approach

* to make it O(1) memory just use the total sum

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(1)$$

#### Code

```kotlin
    fun minimumAverageDifference(n: IntArray)=run{
        var s=0L; val t=n.sumOf{it+0L};
        n.indices.minBy{i->s+=n[i];abs(s/(i+1)-(t-s)/max(1,n.size-1-i))}
    }
```
```rust
    pub fn minimum_average_difference(n: Vec<i32>) -> i32 {
        let (mut s, t) = (0, n.iter().fold(0, |a,&b|a+b as i64));
        zip(&n,1..).map(|(&x,i)|{ s += x as i64;
            (s/i - (t-s)/(n.len()as i64-i).max(1)).abs()
        }).position_min().unwrap() as i32
    }
```

