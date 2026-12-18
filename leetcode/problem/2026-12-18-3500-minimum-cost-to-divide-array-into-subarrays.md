---
layout: leetcode-entry
title: "3500. Minimum Cost to Divide Array Into Subarrays"
permalink: "/leetcode/problem/2026-12-18-3500-minimum-cost-to-divide-array-into-subarrays/"
leetcode_ui: true
entry_slug: "2026-12-18-3500-minimum-cost-to-divide-array-into-subarrays"
---

[3500. Minimum Cost to Divide Array Into Subarrays](https://leetcode.com/problems/minimum-cost-to-divide-array-into-subarrays/solutions/8652401/kotlin-rust-by-samoylenkodmitry-5izd/) hard
[substack](https://dmitriisamoilenko.substack.com/p/18122026-3500-minimum-cost-to-divide?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/R2puaDfovJs)

https://dmitrysamoylenko.com/leetcode/

![18.12.2026.webp](/assets/leetcode_daily_images/18.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1576

#### Problem TLDR

Split for min (sum_pref+i*k)*sum_range_cost

#### Intuition

Used the hints
```j
    // 1 2 | 3 4 5 | 6 7
    //i  1       2     3
    //s  3      12    13
    //   3      24    39  i*s
    //                    ????
    //               6 7 6 7 67
    //       3 4 5 3 4 5
    //               6 7
    //       3 4 5   6 7
    // 1 2   3 4 5   6 7
```
Write a trivial dfs dp, then remove the cnt argument.
For the array of costs that slit as (1+2)*1 + (3+4+5)*2 + (6+7)*3 we can use the suffix sum instead: suf[6]+suf[3]+suf[1]

#### Approach

* kotlin `scan` for prefixes

#### Complexity

- Time complexity:
$$O(n^2)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun minimumCost(n: IntArray, c: IntArray, k: Int)=object:HashMap<Int,Long>(){
        val pref = n.scan(0, Int::plus); init{this[n.size]=0}
        fun f(i: Int): Long = getOrPut(i) { var cost = 0L
            (i..<n.size).minOf {cost += c[it]; cost*pref[it+1]+f(it+1)} + k*cost
        }
    }.f(0)
```
```rust
    pub fn minimum_cost(mut n: Vec<i32>, c: Vec<i32>, k: i32) -> i64 {
        let (m, mut d) = (n.len(), [0; 1001]); for i in 1..m { n[i] += n[i - 1] }
        for i in (0..m).rev() { let mut cst = 0;
            d[i] = (i..m).map(|j| { cst += c[j] as i64; cst * n[j] as i64 + d[j + 1] })
                .min().unwrap() + k as i64 * cst } d[0]
    }
```

