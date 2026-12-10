use avian3d::prelude::{CollisionEnd, CollisionEventsEnabled};
use bevy::prelude::{ChildOf, Commands, Entity, GlobalTransform, On, Plugin, Query, ResMut, With};

use super::construct::Armor;
use crate::components::{InfantryChassis, ProjectileLaunchDir};
use crate::robomaster::power_rune::prelude::{PowerRune, Projectile};
use crate::statistic::ProjectileStatistics;

fn handle_armor_collision(
    event: On<CollisionEnd>,
    mut commands: Commands,
    mut stats: ResMut<ProjectileStatistics>,
    projectiles: Query<(Entity, Option<&ProjectileLaunchDir>), With<Projectile>>,
    armors: Query<&GlobalTransform, With<Armor>>,
    chassis_q: Query<&GlobalTransform, With<InfantryChassis>>,
    runes: Query<(), With<PowerRune>>,
    child_of: Query<&ChildOf>,
) {
    let projectile_body1 = event.body1.and_then(|body| projectiles.get(body).ok());
    let projectile_body2 = event.body2.and_then(|body| projectiles.get(body).ok());

    let (projectile_entity, launch_dir) = match (projectile_body1, projectile_body2) {
        (Some(p), _) => p,
        (_, Some(p)) => p,
        _ => return,
    };

    let other_collider = if projectile_body1.is_some() {
        event.collider2
    } else {
        event.collider1
    };

    let armor_entity = if armors.contains(other_collider) {
        Some(other_collider)
    } else {
        child_of
            .iter_ancestors(other_collider)
            .find(|ancestor| armors.contains(*ancestor))
    };

    if let Some(armor_ent) = armor_entity {
        // 仅允许正面入射判命中：防止弹丸穿透空心车体从背面撞到对面装甲板虚高命中率
        let mut front_hit = true;
        if let (Some(dir), Ok(armor_tf)) = (launch_dir, armors.get(armor_ent)) {
            if let Some(chassis_tf) = child_of
                .iter_ancestors(armor_ent)
                .find_map(|ancestor| chassis_q.get(ancestor).ok())
            {
                let outward = armor_tf.translation() - chassis_tf.translation();
                let horiz_sq = outward.x * outward.x + outward.z * outward.z;
                if horiz_sq > 1e-6 {
                    front_hit = (dir.0.x * outward.x + dir.0.z * outward.z) < 0.0;
                }
            }
        }
        // Disable collision events for this projectile so it only counts once
        commands
            .entity(projectile_entity)
            .remove::<CollisionEventsEnabled>();
        stats.mark_resolved(projectile_entity, front_hit);
        return;
    }

    let hit_rune = runes.contains(other_collider)
        || child_of
            .iter_ancestors(other_collider)
            .any(|ancestor| runes.contains(ancestor));
    if hit_rune {
        return;
    }

    // 弹丸撞到地面、墙壁或非装甲结构时立即结算为脱靶，避免在空中或落地后延迟结算
    commands
        .entity(projectile_entity)
        .remove::<CollisionEventsEnabled>();
    stats.mark_resolved(projectile_entity, false);
}

#[derive(Default)]
pub(super) struct ArmorCollisionPlugin;

impl Plugin for ArmorCollisionPlugin {
    fn build(&self, app: &mut bevy::app::App) {
        app.add_observer(handle_armor_collision);
    }
}
