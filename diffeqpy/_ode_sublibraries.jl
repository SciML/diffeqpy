module _DiffEqPySublibraries

import Pkg

function load_sublibrary(name, uuid, compat)
    id = Base.PkgId(Base.UUID(uuid), name)
    versions = Pkg.Types.semver_spec(compat)
    package = get(Base.loaded_modules, id, nothing)
    if package === nothing
        dependency = get(Pkg.dependencies(), id.uuid, nothing)
        if dependency === nothing || dependency.version === nothing ||
                !(dependency.version in versions) || Base.locate_package(id) === nothing
            spec = Pkg.PackageSpec(; name, uuid = id.uuid, version = versions)
            Pkg.add(spec; preserve = Pkg.PRESERVE_ALL)
        end
        package = Base.require(id)
    end
    version = Base.pkgversion(package)
    if version === nothing || !(version in versions)
        error("Loaded $name version $version is incompatible with diffeqpy (requires $compat)")
    end
    return package
end

function import_into(facade::Module, package::Module)
    name = nameof(package)
    if !isdefined(facade, name)
        Core.eval(facade, :(const $name = $package))
        Core.eval(facade, Expr(:using, Expr(:., :., name)))
    end
    return nothing
end

end
