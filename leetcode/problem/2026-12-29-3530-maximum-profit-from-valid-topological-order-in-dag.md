---
layout: leetcode-entry
title: "3530. Maximum Profit from Valid Topological Order in DAG"
permalink: "/leetcode/problem/2026-12-29-3530-maximum-profit-from-valid-topological-order-in-dag/"
leetcode_ui: true
entry_slug: "2026-12-29-3530-maximum-profit-from-valid-topological-order-in-dag"
---

[3530. Maximum Profit from Valid Topological Order in DAG](https://leetcode.com/problems/maximum-profit-from-valid-topological-order-in-dag/solutions/8666949/kotlin-rust-by-samoylenkodmitry-cwia/) hard
[substack](https://dmitriisamoilenko.substack.com/p/29122026-3530-maximum-profit-from?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/vS8I30SvnCE)

https://dmitrysamoylenko.com/leetcode/

![29.12.2026.webp](/assets/leetcode_daily_images/29.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1587

#### Problem TLDR

Max topological sum i*score[v]

#### Intuition

Didn't solve.
instead of considering each node individually consider entire visited set as a state. Do dp[new state] = max(dp[new state], dp[old state] + score).

#### Approach

* empty nodes gives TLE on a HashMap solution

#### Complexity

- Time complexity:
$$O(n2^n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun maxProfit(n: Int, e: Array<IntArray>, c: IntArray) = HashMap<Int, Int>().run {
        val p = IntArray(n); for ((a, b) in e) p[b] = 1 shl a or p[b]
        fun dfs(s: Int, k: Int): Int = getOrPut(s) { (0..<n).maxOf {
            val t = 1 shl it or s
            if (t > s && s or p[it] == s) k * c[it] + dfs(t, k + 1) else 0
        }}
        if (e.size<1) c.sorted().zip(1..n).sumOf{(a,b)->a*b} else dfs(0, 1)
    }
```
```rust
    pub fn max_profit(n: i32, e: Vec<Vec<i32>>, score: Vec<i32>) -> i32 {
        let (m, mut p) = (1 << n, [0; 22]); for x in e { p[x[1] as usize] |= 1 << x[0] }
        let mut f = vec![-1; m]; f[0] = 0;
        for s in 1..m { for v in 0..n as usize {
            let (k, t, c) = (s.count_ones() as i32, s ^ 1 << v, score[v]);
            if f[t] >= 0 && t | p[v] == t { f[s] = f[s].max(f[t] + k * c) }
        }} f[m - 1]
    }
```

